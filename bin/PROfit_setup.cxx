#include "PROfit_common.h"

// Spline index of an --inject-systs / --inject-systs-cv name (spline name or plotname), -1 if unknown.
static int find_spline_index(const PROsyst &systs, const PROconfig &config, const std::string &name) {
    auto it = std::find(systs.spline_names.begin(), systs.spline_names.end(), name);
    if(it == systs.spline_names.end()) {
        for(const auto &[xml_name, plot_name]: config.m_mcgen_variation_plotname_map) {
            if(name == plot_name) {
                it = std::find(systs.spline_names.begin(), systs.spline_names.end(), xml_name);
                break;
            }
        }
    }
    return it == systs.spline_names.end() ? -1 : (int)std::distance(systs.spline_names.begin(), it);
}

// File-name tag for an --inject-data point, e.g. "dmsq3_sinsq2thmm0.25". Values use the short form
// unless it doesn't round-trip, so distinct points never share a cached binary.
static std::string inject_tag(const PROpt &options) {
    std::string tag;
    for(const auto &[name, value]: options.inject_data_osc_params) { // std::map: sorted by name
        std::ostringstream v; v << value;
        if(std::stof(v.str()) != value) { v.str(""); v << std::setprecision(std::numeric_limits<float>::max_digits10) << value; }
        tag += (tag.empty() ? "" : "_") + name + v.str();
    }
    for(char &c: tag) if(!std::isalnum((unsigned char)c) && c != '.' && c != '-' && c != '_') c = '_';
    return tag;
}

// Real data + --inject-data with a data <model>: process data like MC (no systs) and return the
// histograms at the injected point, ready to be cached like CreatePROdata's output.
static std::vector<PROdata> CreateInjectedPROdata(const PROconfig &dataconfig, const PROpt &options) {
    PROpeller dataprop;
    std::vector<std::vector<SystStruct>> nosysts;
    PROcess_CAFAna(dataconfig, nosysts, dataprop, options.noxrootd);
    std::unique_ptr<PROmodel> datamodel = get_model_from_string(dataconfig, dataprop);
    // Values are given in linear units (like -i/--inject); un-injected params stay at their defaults.
    Eigen::VectorXf dataparams = datamodel->default_val;
    for(const auto &[name, value]: options.inject_data_osc_params) {
        auto it = std::find(datamodel->param_names.begin(), datamodel->param_names.end(), name);
        if(it == datamodel->param_names.end()) {
            log<LOG_ERROR>(L"%1% || --inject-data parameter %2% is not in the data model %3%.") % __func__ % name.c_str() % datamodel->param_names;
            exit(EXIT_FAILURE);
        }
        size_t j = std::distance(datamodel->param_names.begin(), it);
        dataparams(j) = datamodel->is_log10[j] ? std::log10(value) : value;
    }
    log<LOG_INFO>(L"%1% || Filling data (%2% events) at injected point %3%") % __func__ % dataprop.NEvent() % dataparams;
    PROsyst emptySyst;
    std::vector<PROdata> alldata;
    for(size_t io = 0; io < dataconfig.m_num_variables; ++io) {
        Eigen::VectorXf vec = CollapseMatrix(dataconfig, FillSpectra(dataconfig, dataprop, emptySyst, *datamodel, dataparams, !options.eventbyevent, io).Spec(), io);
        alldata.push_back(PROdata(vec, vec.array().sqrt()));
    }
    return alldata;
}

PROdata construct_data(std::vector<PROdata> &variable_data, bool use_real_data, const PROconfig &config, const PROpeller &prop, const PROmodel &model, const std::vector<PROsyst> &variable_systs, const Eigen::VectorXf &fakedataparams, const PROpt &options) {
    PROdata data;
    std::uniform_int_distribution<uint32_t> dseed(0, std::numeric_limits<uint32_t>::max());
    if(use_real_data){
        PROconfig dataconfig;
        if(!options.data_xml.empty()){
            // Explicit --data flag takes precedence. Force the data config onto the same
            // fitting variable as the MC config — the two must agree bin-for-bin, and a
            // hand-written data XML will not carry a fit="true" of its own.
            dataconfig = PROconfig(options.data_xml, options.rateonly, (int)config.i_prime);
        } else {
            // Use embedded <data> section from the unified XML
            log<LOG_INFO>(L"%1% || Using embedded <data> section from XML for data config") % __func__;
            dataconfig = config.BuildDataConfig();
        }
        std::string dataBinName = options.analysis_tag+"_data.bin";
        for(size_t i = 0; i < dataconfig.m_num_channels; ++i) {
            size_t nsubch = dataconfig.m_num_subchannels[i];
            if(nsubch != 1) {
                log<LOG_ERROR>(L"%1% || Data xml required to have exactly 1 subchannel per channel. Found %2% for channel %3%")
                    % __func__ % nsubch % i;
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            std::string &subchname = dataconfig.m_subchannel_names[i][0];
            if(subchname != "data") {
                log<LOG_ERROR>(L"%1% || Data subchannel required to be called \"data.\" Found name %2% for channel %3%")
                    % __func__ % subchname.c_str() % i;
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
        }
        if(!PROconfig::SameChannels(config, dataconfig)) {
            log<LOG_ERROR>(L"%1% || Require data and MC to have same channels. A difference was found, check messages above.")
                % __func__;
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }

        const bool inject = !options.inject_data_osc_params.empty();
        if(inject && !dataconfig.m_has_model) {
            log<LOG_ERROR>(L"%1% || --inject-data requires a <model> in the data config: add a <model> inside <data>, "
                           L"or set <data inherit_model=\"true\">. Terminating.") % __func__;
            exit(EXIT_FAILURE);
        }
        // Observed statistical overlap (opt-in via overlap_matching_vars on data MCFiles), kept
        // out of _data.bin, which is unchanged without the opt-in.
        const bool data_overlap = dataconfig.HasOverlapMatching();
        const std::string dataOverlapBinName = options.analysis_tag+"_overlap_data.bin";
        // Reweighted data carry no shared cells, and the overlap cache is not keyed by the point.
        if(inject && (data_overlap || prop.overlap)) {
            log<LOG_ERROR>(L"%1% || --inject-data does not support statistical overlap (overlap_matching_vars) yet. Terminating.") % __func__;
            exit(EXIT_FAILURE);
        }
        // The injected point is in the name, so a binary is only reused at the same point.
        if(inject) dataBinName = options.analysis_tag + "_data_inject_" + inject_tag(options) + ".bin";
        if((*options.process_command) || (!std::filesystem::exists(dataBinName)) || (data_overlap && !std::filesystem::exists(dataOverlapBinName))){
            log<LOG_INFO>(L"%1% || Processing Data Spectrum and saving to binary output also: %2%") % __func__ % dataBinName.c_str();

            //Process the CAF files to grab and fill spectrum directly
            std::vector<PROdata> alldata = inject ? CreateInjectedPROdata(dataconfig, options) : CreatePROdata(dataconfig);
            PROdata::saveVector(dataconfig, alldata, dataBinName);
            if(data_overlap) {
                std::vector<OverlapCells> cells;
                for(const auto &d : alldata) cells.push_back(d.overlap);
                SaveDataOverlap(dataOverlapBinName, dataconfig.hash, cells);
            }
            data = alldata[config.i_prime];
            //data.save(dataconfig,dataBinName);
            
            for(size_t io = 0; io < dataconfig.m_num_variables; ++io)
                variable_data.push_back(alldata[io]);

            log<LOG_INFO>(L"%1% || Done processing Data from XML defined root files, and saving to binary output also: %2%") % __func__ % dataBinName.c_str();
        }else{
            log<LOG_INFO>(L"%1% || Loading Data from precalc binary input: %2%") % __func__ % dataBinName.c_str();
            //data.load(dataBinName);
            std::vector<PROdata> alldata;
            PROdata::loadVector(alldata, dataBinName);
            if(data_overlap) {
                uint32_t overlap_hash = 0;
                const std::vector<OverlapCells> cells = LoadDataOverlap(dataOverlapBinName, overlap_hash);
                if((overlap_hash != dataconfig.hash || cells.size() != alldata.size()) && !options.force) {
                    log<LOG_ERROR>(L"%1% || ERROR data overlap file %2% (hash %3%) does not match the data config (hash %4%). Re-run process.")
                        % __func__ % dataOverlapBinName.c_str() % overlap_hash % dataconfig.hash;
                    exit(EXIT_FAILURE);
                }
                for(size_t io = 0; io < alldata.size() && io < cells.size(); ++io) {
                    alldata[io].has_overlap = true;
                    alldata[io].overlap = cells[io];
                }
            }
            data = alldata[config.i_prime];
            //data.save(dataconfig,dataBinName);

            for(size_t io = 0; io < dataconfig.m_num_variables; ++io)
                variable_data.push_back(alldata[io]);

            log<LOG_INFO>(L"%1% || Done loading. Config hash (%2%) and binary loaded Data (%3%) hash are here. ") % __func__ %  dataconfig.hash % data.hash;
            if(dataconfig.hash!=data.hash){
                if(options.force){
                    log<LOG_WARNING>(L"%1% || WARNING config hash (%2%) and binary loaded data (%3%) hash not compatable! ") % __func__ %  dataconfig.hash % data.hash ;
                    log<LOG_WARNING>(L"%1% || WARNING But we are forcing ahead, be SUPER clear and happy you understand what your doing.  ") % __func__;
                }else{
                    log<LOG_ERROR>(L"%1% || ERROR config hash (%2%) and binary loaded data (%3%) hash not compatable! ") % __func__ %  dataconfig.hash % data.hash ;
                    // NOT "return 1": PROdata(size_t) is non-explicit, so that would
                    // silently continue with a 1-bin zero data spectrum.
                    exit(EXIT_FAILURE);
                }
            }
        }

        if(data_overlap)
            log<LOG_INFO>(L"%1% || Observed statistical overlap in the data: %2%") % __func__ % DescribeOverlap(data).c_str();

        // Cache the Asimov injected spectrum; any Poisson throw is applied fresh each run.
        if(inject && options.poisson_throw)
            for(auto &d: variable_data) {
                PROspec thrown = PROspec::PoissonVariation(PROspec(d.Spec(), d.Error()), dseed(PROseed::global_rng));
                d = PROdata(thrown.Spec(), thrown.Spec().array().sqrt());
            }
    }//if no data, use injected or fake data;
    else{
        if(!options.inject_data_osc_params.empty()) {
            log<LOG_ERROR>(L"%1% || --inject-data reweights real data, but this run uses fake data (no -d/--data, no embedded "
                           L"<data> section, or --use-fake-data). Use -i/--inject for a fake-data signal. Terminating.") % __func__;
            exit(EXIT_FAILURE);
        }
        log<LOG_INFO>(L"%1% || Going to get fake data set up for each variable.") % __func__ ;
        // With MC overlap the fake data carries the cells its own truth implies.
        auto fake_overlap = [&](size_t io) {
            return ComputeOverlapFractions(config, prop, model, fakedataparams.head(model.nparams), io);
        };
        for(size_t io = 0; io < config.m_num_variables; ++io) {
            // plot="false" only suppresses drawing; the fitting variable always needs real
            // fake-data, so i_prime bypasses the flag here and in the Asimov branch below
            // (matching the variable_systs build, which also special-cases i_prime).
            if (options.pseudo_experiment && io == config.i_prime) {
                // True FC-style pseudo-experiment for the i_prime variable.
                // Same recipe as src/PROfc.cxx::fc_worker's per-PE body:
                //   1. Throw the spline prior (truncated to each box, correlated blocks jointly).
                //   2. Build the shifted spectrum.
                //   3. Add a covariance fluctuation scaled by that spectrum (ThrowCovarianceShift),
                //      Poisson-variate.
                std::normal_distribution<float> d;
                const size_t nphys   = model.nparams;
                const size_t nspline = variable_systs[io].GetNSplines();

                const Eigen::MatrixXf frac_root = CovarianceThrowRoot(config, variable_systs[io]);

                // Splines named in --inject-systs are held at their injected value; the rest are
                // thrown, correlated partners of a held spline from the prior conditional on it.
                // This runs before syst selection, PROjector and --fix, so it throws the XML prior
                // of every spline.
                std::vector<char> held(nspline, 0);
                for (const auto &[name, shift]: options.injected_systs) {
                    const int idx = find_spline_index(variable_systs[io], config, name);
                    if (idx >= 0) held[idx] = 1;
                }

                Eigen::VectorXf throws = fakedataparams;
                std::optional<SplinePriorSampler> prior_sampler;
                try {
                    prior_sampler.emplace(config, variable_systs[io], held,
                                          Eigen::VectorXf(fakedataparams.segment(nphys, nspline)), true);
                } catch(const std::exception &e) {
                    log<LOG_ERROR>(L"%1% || Cannot throw the spline prior for --pseudo-experiment: %2%") % __func__ % e.what();
                    exit(EXIT_FAILURE);
                }
                prior_sampler->Throw(throws.segment(nphys, nspline), PROseed::global_rng, d);

                PROspec shifted = FillSpectra(config, prop, variable_systs[io], model,
                                              throws, !options.eventbyevent, io);
                PROdata pseudo;
                if(!prop.overlap) {
                    PROspec newSpec = PROspec::PoissonVariation(
                        PROspec(CollapseMatrix(config, shifted.Spec(), io)
                                    + ThrowCovarianceShift(config, frac_root, shifted.Spec(), PROseed::global_rng, d, io),
                                CollapseMatrix(config, shifted.Error(), io)),
                        dseed(PROseed::global_rng));
                    pseudo = PROdata(newSpec.Spec(), newSpec.Error());
                } else {
                    const PROspec mean(CollapseMatrix(config, shifted.Spec(), io)
                                           + ThrowCovarianceShift(config, frac_root, shifted.Spec(), PROseed::global_rng, d, io),
                                       CollapseMatrix(config, shifted.Error(), io));
                    const OverlapFractions frac = fake_overlap(io);
                    pseudo = MakeToyData(mean, &frac, true, dseed(PROseed::global_rng));
                    log<LOG_INFO>(L"%1% || Pseudo-experiment overlap: %2%") % __func__ % DescribeOverlap(pseudo).c_str();
                }

                const int nheld = (int)std::count(held.begin(), held.end(), 1);
                log<LOG_INFO>(L"%1% || Generated FC-style pseudo-experiment for i_prime variable %2% "
                              L"(splines thrown=%3%, held at injected value=%4%, cov modes thrown=%5%).")
                    % __func__ % io % ((int)nspline - nheld) % nheld % (int)frac_root.cols();

                // List the spline pulls (in sigma) that produced this pseudo-experiment.
                std::string thrown_str;
                for (size_t i = 0; i < nspline; ++i) {
                    const std::string sn = i < variable_systs[io].spline_names.size()
                        ? variable_systs[io].spline_names[i] : ("spline#" + std::to_string(i));
                    thrown_str += sn + "=" + std::to_string(throws((int)(i + nphys))) + (held[i] ? " (injected)" : "");
                    if (i + 1 < nspline) thrown_str += ", ";
                }
                log<LOG_INFO>(L"%1% || Pseudo-experiment thrown spline pulls (sigma): %2%")
                    % __func__ % thrown_str.c_str();

                // A pseudo-experiment re-measures any physics prior about the injected truth too.
                pseudo.physics_prior_centers = ToyPhysicsPriorCenters(model, fakedataparams.head(nphys), true, PROseed::global_rng);
                for (size_t k = 0; k < model.physics_priors.size(); ++k)
                    log<LOG_INFO>(L"%1% || Pseudo-experiment physics prior on %2%: centre %3% (XML %4%).")
                        % __func__ % model.physics_priors[k].name.c_str()
                        % pseudo.physics_prior_centers[k] % model.physics_priors[k].center;
                variable_data.push_back(pseudo);
                continue;
            }

            const bool fill_this_variable = config.m_channel_variable_plot_bool.at(io) || io == config.i_prime;
            PROspec data_spec = fill_this_variable ?  FillSpectra(config, prop, variable_systs[io], model, fakedataparams, !options.eventbyevent, io) : PROspec(config.m_num_variable_bins_total[io]) ;
            if(prop.overlap && fill_this_variable) {
                // The overlap throw works on collapsed bins (the cells live there); without
                // --poisson-throw this is the Asimov spectrum carrying its expected cells.
                const Eigen::VectorXf mean = CollapseMatrix(config, data_spec.Spec(), io);
                const OverlapFractions frac = fake_overlap(io);
                variable_data.push_back(MakeToyData(PROspec(mean, mean.array().max(0.0f).sqrt()), &frac,
                                                    options.poisson_throw, options.poisson_throw ? dseed(PROseed::global_rng) : 0));
                if(io == config.i_prime)
                    log<LOG_INFO>(L"%1% || Fake-data overlap (%2%): %3%") % __func__ % (options.poisson_throw ? "Poisson-thrown" : "Asimov") % DescribeOverlap(variable_data.back()).c_str();
                continue;
            }
            if(options.poisson_throw) data_spec = PROspec::PoissonVariation(data_spec, dseed(PROseed::global_rng));
            Eigen::VectorXf data_vec = CollapseMatrix(config, data_spec.Spec(), io);
            variable_data.push_back(PROdata(data_vec, data_vec.array().sqrt()));
        }
    }

    data = variable_data[config.i_prime];
    return data;
}

Eigen::VectorXf make_fakedata_params(Eigen::VectorXf &fake_data_osc_param_vector, const PROconfig &config, const PROpt &options, const PROmodel &model, const PROsyst &systs) {
    //loop over input fake data physics params and check/set
    for(const auto &[name, value]: options.fake_data_osc_params) {
        const auto it = std::find(model.param_names.begin(), model.param_names.end(), name);
        if(it == std::end(model.param_names)) {
            log<LOG_ERROR>(L"%1% || Unrecognized model parameter name %2%.\n"
                    L"Valid names for model %3% are %4%") %
                __func__% name.c_str()% config.m_model_tag.c_str()%
                model.param_names;
            exit(1);
        }
        int loc = std::distance(model.param_names.begin(), it);
        fake_data_osc_param_vector(loc) = model.is_log10[loc] ? std::log10(value) : value;
        log<LOG_INFO>(L"%1% Set fake data injected parameter %2% to value %3%, internally %4%") % __func__ % name.c_str() % value % fake_data_osc_param_vector(loc);
    }

    //Spline fake data injection studies
    Eigen::VectorXf fakedataparams = Eigen::VectorXf::Constant(model.nparams + systs.GetNSplines(), 0);
    for(size_t i = 0; i < model.nparams; ++i) fakedataparams(i) = fake_data_osc_param_vector(i);
    log<LOG_INFO>(L"%1% || model.default_val: %2%") % __func__ % model.default_val;
    log<LOG_INFO>(L"%1% || fake_data_osc_param_vector: %2%") % __func__ % fake_data_osc_param_vector;
    if(fakedataparams.size() >= 2) {
        log<LOG_INFO>(L"%1% || fakedataparams (physics portion): %2% %3%") % __func__ % fakedataparams(0) % fakedataparams(1);
    } else if(fakedataparams.size() == 1) {
        log<LOG_INFO>(L"%1% || fakedataparams (physics portion): %2%") % __func__ % fakedataparams(0);
    } else {
        log<LOG_INFO>(L"%1% || fakedataparams (physics portion): empty") % __func__;
    }
    for(const auto& [name, shift]: options.injected_systs) {
        log<LOG_INFO>(L"%1% || Injected syst: %2% shifted by %3%") % __func__ % name.c_str() % shift;

        const int idx = find_spline_index(systs, config, name);
        if(idx < 0) {
            log<LOG_ERROR>(L"%1% || Error: Unrecognized spline %2%. Ignoring this injected shift.") % __func__ % name.c_str();
            continue;
        }
        fakedataparams(idx+model.nparams) = shift;
    }
    return fakedataparams;
}

void make_param_vectors(Eigen::VectorXf &fakeDataParams, Eigen::VectorXf &CVParams, const PROconfig &config, const PROpt &options, const PROmodel &model, const PROsyst &systs, const Eigen::VectorXf &fake_data_osc_param_vector) {
    for(const auto& [name, shift]: options.cv_injected_systs) {
        log<LOG_INFO>(L"%1% || Injected syst: %2% shifted by %3%") % __func__ % name.c_str() % shift;

        const int idx = find_spline_index(systs, config, name);
        if(idx < 0) {
            log<LOG_ERROR>(L"%1% || Error: Unrecognized spline %2%. Ignoring this injected shift.") % __func__ % name.c_str();
            continue;
        }
        CVParams(idx+model.nparams) = shift;
    }

    for(long i = 0; i < fake_data_osc_param_vector.size(); ++i) {
        fakeDataParams(i) = fake_data_osc_param_vector(i);
        CVParams(i) = model.default_val(i); // Set default here, cv-injected below
    }
    //loop over input CV physics params and check/set
    for(const auto &[name, value]: options.cv_osc_params) {
        const auto it = std::find(model.param_names.begin(), model.param_names.end(), name);
        if(it == std::end(model.param_names)) {
            log<LOG_ERROR>(L"%1% || Unrecognized model parameter name %2%.\n"
                    L"Valid names for model %3% are %4%") %
                __func__% name.c_str()% config.m_model_tag.c_str()%
                model.param_names;
            exit(1);
        }
        int loc = std::distance(model.param_names.begin(), it);
        CVParams(loc) = model.is_log10[loc] ? std::log10(value) : value;
        log<LOG_INFO>(L"%1% Set CV injected parameter %2% to value %3%, internally %4%") % __func__ % name.c_str() % value % fake_data_osc_param_vector(loc);
    }
}

// Fill `ref` from a <tag>_<out>_global_fit.txt as print_global_fit_results writes it: a header,
// then one "name : value" line per parameter. Physics lines carry the param_name and the value in
// the parameter vector's own units (log10 where is_log10); spline lines carry the plotname, which
// need not be unique, so a repeated plotname takes the next spline that has it. Returns which
// entries of `ref` the file set.
static std::vector<bool> read_cov_reference_file(const std::string &path, const PROconfig &config, const PROmodel &model,
                                                 const PROsyst &systs, std::vector<float> &ref) {
    const size_t nphys = model.nparams, nsyst = systs.GetNSplines();
    std::vector<bool> set(nphys + nsyst, false);
    std::ifstream in(path);
    if(!in) {
        log<LOG_ERROR>(L"%1% || Cannot open --cov-reference-file %2%.") % __func__ % path.c_str();
        exit(EXIT_FAILURE);
    }
    auto trim = [](const std::string &s) {
        const size_t b = s.find_first_not_of(" \t\r"), e = s.find_last_not_of(" \t\r");
        return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
    };
    auto plotname = [&](size_t s) {
        const auto it = config.m_mcgen_variation_plotname_map.find(systs.spline_names[s]);
        return it == config.m_mcgen_variation_plotname_map.end() ? systs.spline_names[s] : it->second;
    };
    std::string line;
    size_t lineno = 0;
    while(std::getline(in, line)) {
        ++lineno;
        const size_t sep = line.rfind(" : "); // plotnames may contain spaces and colons
        if(sep == std::string::npos) continue; // header, blank lines
        const std::string name = trim(line.substr(0, sep)), text = trim(line.substr(sep + 3));
        char *end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if(text.empty() || *end != '\0' || std::isnan(value)) {
            log<LOG_ERROR>(L"%1% || %2% line %3%: '%4%' is not a number.") % __func__ % path.c_str() % lineno % text.c_str();
            exit(EXIT_FAILURE);
        }
        long idx = -1;
        bool seen = false;
        const auto pit = std::find(model.param_names.begin(), model.param_names.end(), name);
        if(pit != model.param_names.end()) {
            idx = std::distance(model.param_names.begin(), pit);
            seen = set[idx];
        } else {
            for(size_t s = 0; s < nsyst && idx < 0; ++s) {
                if(systs.spline_names[s] != name && plotname(s) != name) continue;
                if(set[nphys + s]) seen = true;
                else idx = nphys + s;
            }
        }
        if(idx < 0 || (seen && (size_t)idx < nphys)) {
            if(seen)
                log<LOG_ERROR>(L"%1% || %2% line %3%: '%4%' is listed more often than this run has parameters of that name.")
                    % __func__ % path.c_str() % lineno % name.c_str();
            else
                log<LOG_ERROR>(L"%1% || %2% line %3%: '%4%' is neither a physics parameter of model %5% %6% nor a spline "
                               "(name or plotname) of this run. Was the file written with another config or systematics selection?")
                    % __func__ % path.c_str() % lineno % name.c_str() % config.m_model_tag.c_str() % model.param_names;
            exit(EXIT_FAILURE);
        }
        ref[idx] = value;
        set[idx] = true;
        if((size_t)idx < nphys && (value < model.lb(idx) || value > model.ub(idx)))
            log<LOG_WARNING>(L"%1% || %2%: %3% = %4% lies outside the parameter's fit range.") % __func__ % path.c_str() % name.c_str() % value;
    }
    std::string missing;
    size_t nset_phys = 0, nset_spline = 0;
    for(size_t i = 0; i < nphys + nsyst; ++i) {
        if(set[i]) { ++(i < nphys ? nset_phys : nset_spline); continue; }
        missing += (missing.empty() ? "" : ", ") + (i < nphys ? model.param_names[i] : plotname(i - nphys));
    }
    log<LOG_INFO>(L"%1% || Covariance reference read from %2%: %3% physics and %4% spline values.")
        % __func__ % path.c_str() % nset_phys % nset_spline;
    if(!missing.empty())
        log<LOG_WARNING>(L"%1% || %2% does not list: %3%. They stay at the model defaults / prior centres.")
            % __func__ % path.c_str() % missing.c_str();
    return set;
}

// --variable-cov / --fixed-cov / --lndet / --cov-reference[-file] become PROconfig::CovarianceOptions,
// which every PROcovariance reads at construction: install them before the first metric is built.
void set_covariance_options(PROconfig &config, const PROpt &options, const PROmodel &model, const PROsyst &systs) {
    const bool fixed = options.cov_mode == PROconfig::CovarianceMode::Fixed;
    const bool references = !options.cov_reference.empty() || !options.cov_reference_file.empty();
    if(options.chi2 == "poisson") {
        if(options.lndet || options.fixed_cov) {
            log<LOG_ERROR>(L"%1% || -c poisson has no covariance matrix: --lndet and --fixed-cov apply to neyman, pearson and CNP only.") % __func__;
            exit(EXIT_FAILURE);
        }
        // Keep a fixed default mode away from a metric that has no M.
        config.m_covariance_options.mode = PROconfig::CovarianceMode::Variable;
        if(references)
            log<LOG_WARNING>(L"%1% || -c poisson has no covariance matrix; ignoring --cov-reference / --cov-reference-file.") % __func__;
        return;
    }
    config.m_covariance_options.mode = options.cov_mode;
    config.m_covariance_options.lndet = options.lndet;
    log<LOG_INFO>(L"%1% || Covariance M: %2% (%3%), ln det M %4%.") % __func__
        % (fixed ? "fixed at the reference prediction" : "variable, rebuilt from the prediction at every tested point")
        % (options.fixed_cov ? "--fixed-cov" : options.variable_cov ? "--variable-cov" : "default")
        % (options.lndet ? "on" : "off");
    if(!options.lndet && !fixed) {
        if(references)
            log<LOG_WARNING>(L"%1% || --cov-reference / --cov-reference-file are only used with --lndet or --fixed-cov; ignoring them.") % __func__;
        return;
    }
    if(options.lndet && fixed)
        log<LOG_WARNING>(L"%1% || With a fixed M, ln det M is a constant: --lndet adds nothing.") % __func__;

    const size_t nphys = model.nparams, nsyst = systs.GetNSplines();
    std::vector<float> ref(nphys + nsyst, 0.0f);
    for(size_t i = 0; i < nphys; ++i) ref[i] = model.default_val(i);
    for(size_t i = 0; i < nsyst && i < (size_t)systs.spline_centers.size(); ++i) ref[nphys + i] = systs.spline_centers(i);
    // The file first, then the pairs, so a pair overrides what the file says for that parameter.
    std::vector<bool> from_file(nphys + nsyst, false);
    if(!options.cov_reference_file.empty())
        from_file = read_cov_reference_file(options.cov_reference_file, config, model, systs, ref);
    bool splines_moved = std::find(from_file.begin() + nphys, from_file.end(), true) != from_file.end();
    size_t overridden = 0;
    for(const auto &[name, value]: options.cov_reference) {
        const auto pit = std::find(model.param_names.begin(), model.param_names.end(), name);
        if(pit != model.param_names.end()) {
            const size_t i = std::distance(model.param_names.begin(), pit);
            if(model.is_log10[i] && !(value > 0)) {
                log<LOG_ERROR>(L"%1% || --cov-reference %2% = %3%: a log10 parameter takes a positive physical value.") % __func__ % name.c_str() % value;
                exit(EXIT_FAILURE);
            }
            ref[i] = model.is_log10[i] ? std::log10(value) : value;
            overridden += from_file[i];
            if(ref[i] < model.lb(i) || ref[i] > model.ub(i))
                log<LOG_WARNING>(L"%1% || --cov-reference %2% = %3% lies outside the parameter's fit range.") % __func__ % name.c_str() % value;
            continue;
        }
        const auto sit = std::find(systs.spline_names.begin(), systs.spline_names.end(), name);
        if(sit != systs.spline_names.end()) {
            const size_t i = nphys + std::distance(systs.spline_names.begin(), sit);
            ref[i] = value;
            overridden += from_file[i];
            splines_moved = true;
            continue;
        }
        log<LOG_ERROR>(L"%1% || --cov-reference: '%2%' is neither a physics parameter of model %3% %4% nor a spline systematic.")
            % __func__ % name.c_str() % config.m_model_tag.c_str() % model.param_names;
        exit(EXIT_FAILURE);
    }
    if(overridden)
        log<LOG_INFO>(L"%1% || --cov-reference overrides %2% value(s) read from %3%.") % __func__ % overridden % options.cov_reference_file.c_str();
    config.m_covariance_options.reference = ref;
    Eigen::VectorXf phys(nphys);
    for(size_t i = 0; i < nphys; ++i) phys(i) = model.is_log10[i] ? std::pow(10.0f, ref[i]) : ref[i];
    log<LOG_INFO>(L"%1% || Covariance reference physics (physical units) %2%") % __func__ % phys;
    if(splines_moved)
        log<LOG_INFO>(L"%1% || Reference splines (sigma, in fit order): %2%")
            % __func__ % Eigen::VectorXf(Eigen::Map<const Eigen::VectorXf>(ref.data() + nphys, nsyst));
}

// Decide which fitter presets this run actually gets, now that both the metric
// choice and the model are known.
//
// The grad-* presets are tuned FOR the analytic gradient: physics-only latin
// hypercube, PSO effectively off, the budget spent on many cheap multistart
// descents. That shape only pays off when a gradient really costs ~one evaluation
// and is exact. Two things can take that away:
//   * --event-by-event (the unbinned strategy demotes to a finite-difference mode),
//   * a model without closed-form get_probs_grad (PROmodel's base class falls back
//     to a central finite difference on the probabilities, so every gradient costs
//     2*nparams extra get_probs calls and carries an O(h^2) truncation error).
// In any of those cases the legacy `good`/`fast` presets are the tuned ones, so use
// them unless the user picked a preset themselves — an explicit -p is always honoured.
void resolve_fit_presets(PROpt &options, const PROconfig &config, const PROmodel &model) {
    std::vector<std::string> reasons;
    if(options.eventbyevent)            reasons.push_back("--event-by-event");
    if(!model.has_analytic_gradient())  reasons.push_back("model '" + config.m_model_tag +
                                                          "' (no closed-form get_probs_grad)");
    if(reasons.empty()) return;

    std::string why = reasons.front();
    for(size_t i = 1; i < reasons.size(); ++i) why += " + " + reasons[i];

    if(!options.preset_user_set) {
        options.fit_preset = {"good", "good"};
        log<LOG_WARNING>(L"%1% || %2%: no analytic gradient available, so the grad-* preset defaults do not apply. "
                L"Defaulting to preset `good` (global and scan) instead. Pass -p explicitly to override.")
            % __func__ % why.c_str();
    } else {
        for(const auto &fit_pre: options.fit_preset) {
            if(fit_pre.rfind("grad-", 0) == 0) {
                log<LOG_WARNING>(L"%1% || Preset `%2%` was requested, but %3% means no analytic gradient is available. "
                        L"The grad-* presets are tuned for it and will be slower/weaker here; `good`/`fast`/`overkill` "
                        L"are the tuned presets for finite-difference gradients. Honouring your explicit choice.")
                    % __func__ % fit_pre.c_str() % why.c_str();
            }
        }
    }
}

// A binned_unconstrained / covariance_to_spline[_uniform] XML entry is never itself a PROsyst
// entry: it expands into "<parent>_bin<j>" or "<parent>_decomp_knob_<k>" (+ "_resid_cov")
// entries. Replace any parent name (typed directly, or pulled in via a shared tag, which
// lists parent AND children) by its children, deduplicated in order, so the subset/excluding
// lookups below only ever see names PROsyst actually registered.
static void expand_derived_parents(std::vector<std::string> &names, const PROconfig &config) {
    std::vector<std::string> expanded;
    for(const std::string &n: names) {
        auto it = config.m_mcgen_variation_children.find(n);
        if(it != config.m_mcgen_variation_children.end()) {
            for(const std::string &child: it->second)
                if(std::find(expanded.begin(), expanded.end(), child) == expanded.end()) expanded.push_back(child);
        } else if(std::find(expanded.begin(), expanded.end(), n) == expanded.end()) {
            expanded.push_back(n);
        }
    }
    names = expanded;
}

// Resolve the names given to --syst-list / --exclude-systs into names PROsyst registered.
// Each token is a tag (every systematic carrying it), a registered name or derived parent, or
// a plotname. A token matching none of these is fatal: a typo must not silently fit the full set.
static std::vector<std::string> resolve_syst_names(const std::vector<std::string> &tokens, const PROconfig &config,
                                                   const std::vector<PROsyst> &variable_systs, const char *flag) {
    auto registered = [&](const std::string &n) {
        for(const PROsyst &s: variable_systs) if(s.HasSyst(n)) return true;
        return false;
    };
    std::vector<std::string> names;
    for(const std::string &s: tokens) {
        bool found = false;
        for(const auto &[syst, tags]: config.m_mcgen_variation_tags) {
            if(std::find(tags.begin(), tags.end(), s) != tags.end()) {
                names.push_back(syst);
                found = true;
            }
        }
        if(!found && (registered(s) || config.m_mcgen_variation_children.count(s))) {
            names.push_back(s);
            found = true;
        }
        if(!found) {
            for(const auto &[xml_name, plot_name]: config.m_mcgen_variation_plotname_map) {
                if(s == plot_name) {
                    names.push_back(xml_name);
                    found = true;
                    break;
                }
            }
        }
        if(found) continue;
        auto src = config.m_mcgen_variation_source_parent.find(s);
        if(src != config.m_mcgen_variation_source_parent.end()) {
            log<LOG_ERROR>(L"%1% || %2%: '%3%' is a source of covariance_to_spline_uniform systematic '%4%' and has no parameters of its own; select '%4%' instead.")
                % __func__ % flag % s.c_str() % src->second.c_str();
        } else {
            log<LOG_ERROR>(L"%1% || %2%: '%3%' matches no systematic built for the fit/plotted variables (not a systematic name, plotname or tag).")
                % __func__ % flag % s.c_str();
        }
        log<LOG_ERROR>(L"Terminating.");
        exit(EXIT_FAILURE);
    }
    expand_derived_parents(names, config);
    // Tags can also carry entries that never become a PROsyst entry of their own (e.g.
    // covariance_to_spline_uniform sources); only the registered members are selectable.
    names.erase(std::remove_if(names.begin(), names.end(), [&](const std::string &n) { return !registered(n); }), names.end());
    return names;
}

void include_or_exclude_systs(std::vector<PROsyst> &variable_systs, const PROconfig &config, const PROpt &options) {
    const bool include = !options.syst_list.empty();
    if(!include && options.systs_excluded.empty()) return;

    const char *flag = include ? "--syst-list" : "--exclude-systs";
    const std::vector<std::string> names = resolve_syst_names(include ? options.syst_list : options.systs_excluded,
                                                              config, variable_systs, flag);
    log<LOG_INFO>(L"%1% || %2% resolves to %3% systematic(s): %4%") % __func__ % flag % names.size() % names;
    if(include && config.m_use_mcstats && std::find(names.begin(), names.end(), config.m_mcstat_systname) == names.end()) {
        log<LOG_INFO>(L"%1% || --syst-list does not include the MC-stat covariance '%2%'; fitting without MC statistical uncertainty.")
            % __func__ % config.m_mcstat_systname.c_str();
    }

    for(size_t io = 0; io < variable_systs.size(); ++io) {
        // variable_systs are built for plot=="true" OR i_prime — the fitting variable must get
        // the selection even when it is not plotted, or the metric silently fits the full set.
        if(!config.m_channel_variable_plot_bool.at(io) && io != config.i_prime) continue;
        PROsyst &syst = variable_systs[io];
        if(include) {
            // Some entries exist only in their own binning's PROsyst (external_covariance,
            // _resid_cov); subset() needs every name to exist.
            std::vector<std::string> here;
            for(const std::string &n: names) if(syst.HasSyst(n)) here.push_back(n);
            syst = syst.subset(here);
        } else {
            syst = syst.excluding(names);
        }
        log<LOG_INFO>(L"%1% || Variable %2%: %3% spline(s) and %4% covariance(s) after %5%.")
            % __func__ % io % syst.GetNSplines() % syst.GetNCovar() % flag;
    }
}

void poisson_covariance_check(const PROpt &options, const PROconfig &config, const PROsyst &systs) {
    // PROjectorSetup does this check itself, after promotion has turned covariances into splines.
    if(options.chi2 != "poisson" || options.projector_config.active()) return;

    // mcstat lives outside covar_names unless --syst-list named it.
    std::vector<std::string> covs = systs.covar_names;
    if(systs.HasSyst(config.m_mcstat_systname)
       && std::find(covs.begin(), covs.end(), config.m_mcstat_systname) == covs.end())
        covs.push_back(config.m_mcstat_systname);
    if(covs.empty()) return;

    log<LOG_ERROR>(L"%1% || The poisson metric has no covariance term, so these covariance systematics would be "
            L"silently ignored: %2%. Remove them with --exclude-systs, or use a covariance metric (neyman/pearson/CNP).")
        % __func__ % covs;
    log<LOG_ERROR>(L"Terminating.");
    exit(EXIT_FAILURE);
}

void prior_correlation_check(const PROconfig &config, const PROsyst &systs, const std::vector<std::string> &all_spline_names) {
    // ValidateCorrelations already made every name a declared Gaussian spline; here only the
    // run's selection can have removed one.
    for(const auto &[a, b, rho] : config.m_mcgen_correlations) {
        for(const std::string &n : {a, b}) {
            if(std::find(systs.spline_names.begin(), systs.spline_names.end(), n) != systs.spline_names.end()) continue;
            if(std::find(all_spline_names.begin(), all_spline_names.end(), n) != all_spline_names.end()) {
                log<LOG_INFO>(L"%1% || <correlation> %2% %3% %4%: '%5%' is excluded from this run, so the pair is dropped "
                        L"(the remaining prior is its exact marginal).") % __func__ % a.c_str() % b.c_str() % rho % n.c_str();
                continue;
            }
            log<LOG_ERROR>(L"%1% || <correlation> %2% %3% %4%: '%5%' is not a spline fit parameter of the fitted variable.")
                % __func__ % a.c_str() % b.c_str() % rho % n.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
    }
}

void prior_sampler_check(const PROconfig &config, const std::vector<PROsyst> &variable_systs) {
    // Build every throw's spline prior once, here, so a correlated block whose box cannot be
    // sampled stops the run before any fit, fc or band starts.
    for(size_t io = 0; io < variable_systs.size(); ++io) {
        if(variable_systs[io].GetNSplines() == 0) continue;
        try {
            SplinePriorSampler(config, variable_systs[io], {}, Eigen::VectorXf(), io == config.i_prime);
        } catch(const std::exception &e) {
            log<LOG_ERROR>(L"%1% || Cannot throw the spline prior of variable %2%: %3%") % __func__ % io % e.what();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
    }
}

void norm_binning_check(const PROconfig &config, const PROsyst &systs) {
    // A norm's response is built per variable, and an event outside a variable's range goes into
    // that variable's copy unshifted. Binned in the fit variable, every event the fit uses is
    // shifted; binned elsewhere, the out-of-range events dilute the response.
    std::string names;
    for(size_t i = 0; i < systs.GetNSplines(); ++i) {
        const auto type = config.m_mcgen_variation_type_map.find(systs.spline_names[i]);
        if(type == config.m_mcgen_variation_type_map.end() || type->second != "norm") continue;
        if((size_t)systs.spline_binnings[i] == config.i_prime) continue;
        names += (names.empty() ? "" : ", ") + systs.spline_names[i] + " (variable " + std::to_string(systs.spline_binnings[i]) + ")";
    }
    if(names.empty()) return;
    log<LOG_WARNING>(L"%1% || Norm systematic(s) not binned in the fit variable (variable %2%): %3%. Events outside the fit variable's range dilute such a norm, so it acts weaker than declared. Bin every norm in the variable being fitted (binning=\"reco\" at process time, or re-run process after changing the fit variable).")
        % __func__ % config.i_prime % names.c_str();
}

void le_sampling_check(const PROconfig &config, const PROmodel &model) {
    const std::vector<size_t> dmsq = model.midpoint_le_dmsq_params();
    if(dmsq.empty() || model.ivars.empty()) return;
    const size_t iv = (size_t)model.ivars[0];

    // Largest |dm^2| the fit can reach; --fix has already pinned the model's bounds.
    double dm2_max = 0;
    size_t dm2_param = dmsq.front();
    for(size_t p : dmsq) {
        const double reach = model.is_log10[p] ? std::pow(10.0, (double)model.ub(p))
                                               : std::max(std::fabs((double)model.lb(p)), std::fabs((double)model.ub(p)));
        if(reach > dm2_max) { dm2_max = reach; dm2_param = p; }
    }
    // The widest truth bin decides: its phase step is the largest.
    double width = 0, lo = 0, hi = 0;
    size_t chan = 0;
    for(size_t ic = 0; ic < config.m_num_channels; ++ic) {
        const PROconfig::Binning &b = config.m_channel_variable_bins[ic][iv];
        for(float w : b.Widths())
            if(w > width) { width = w; chan = ic; lo = b.Edges().front(); hi = b.Edges().back(); }
    }
    if(!(width > 0) || !(dm2_max > 0)) return;

    const double k = 1.266932679;                    // phase = k dm^2[eV^2] L/E[km/GeV]
    const double alias = M_PI / (k * width);         // every bin centre at the same phase
    const double reliable = alias / 2;               // phase step pi/2 per bin (Nyquist)
    const double max_width = M_PI / (2 * k * dm2_max);
    const long min_bins = (long)std::ceil((hi - lo) / max_width);
    auto num = [](double x) { std::ostringstream s; s << std::setprecision(3) << x; return s.str(); };
    const std::string &label = config.m_channel_variable_xaxis_labels[chan][iv];
    const std::string &pname = model.param_names[dm2_param];

    // 10% tolerance, so Delta = 0.0125 at 100 eV^2 (e.g. 200 bins over 0-2.5) still passes.
    if(dm2_max <= 1.1 * reliable) {
        log<LOG_INFO>(L"%1% || True L/E binning (variable %2%, widest bin %3% km/GeV): binned predictions are reliable up to dm^2 = %4% eV^2 and alias at %5% eV^2; this fit reaches dm^2 = %6% eV^2 (%7%).")
            % __func__ % iv % num(width).c_str() % num(reliable).c_str() % num(alias).c_str() % num(dm2_max).c_str() % pname.c_str();
        return;
    }
    log<LOG_WARNING>(L"%1% || TRUE L/E BINNING TOO COARSE for the dm^2 range of this fit. Variable %2% (%3%, channel %4%) has bins %5% km/GeV wide, and binned predictions evaluate the oscillation at the midpoint of each bin.")
        % __func__ % iv % label.c_str() % config.m_channel_names[chan].c_str() % num(width).c_str();
    log<LOG_WARNING>(L"%1% || Those midpoints alias at dm^2 = %2% eV^2: every bin then sits at the same oscillation phase and the prediction is wrong by up to 100%%. Already above about %3% eV^2 (half of that) reco bins with a narrow L/E spread, e.g. high energies at a near detector, can be off by tens of percent.")
        % __func__ % num(alias).c_str() % num(reliable).c_str();
    log<LOG_WARNING>(L"%1% || This fit reaches dm^2 = %2% eV^2 (the upper bound of %3%). To fix: make the true L/E bins at most %4% km/GeV wide (at least %5% bins over %6% to %7% km/GeV), or keep %3% below %8% eV^2. See the best-practices guide, section 'The bin width'.")
        % __func__ % num(dm2_max).c_str() % pname.c_str() % num(max_width).c_str() % min_bins % num(lo).c_str() % num(hi).c_str() % num(reliable).c_str();
}

void stat_overlap_check(const PROpt &options, const PROpeller &prop, const PROmodel &model, const PROdata &data, bool use_real_data) {
    const bool mc_overlap = (bool)prop.overlap;
    if(!mc_overlap && !data.has_overlap) return;
    auto fatal = [](const std::string &msg) {
        log<LOG_ERROR>(L"stat_overlap_check || %1%") % msg.c_str();
        log<LOG_ERROR>(L"Terminating.");
        exit(EXIT_FAILURE);
    };

    if(options.chi2 != "neyman")
        fatal("statistical overlap between analyses is only supported by the neyman metric; got " + options.chi2 +
              (options.chi2_user_set ? "" : " (the default)") + ". Pass -c neyman.");
    if(mc_overlap && model.uses_get_counts())
        fatal("statistical overlap is not supported for visible-decay models.");
    // Toys and the fit statistic must treat the overlap the same way.
    if(use_real_data && mc_overlap && !data.has_overlap)
        fatal("the MC MCFiles carry overlap_matching_vars but the data MCFiles do not: the data fit would ignore the overlap while every toy carries it. Add overlap_matching_vars to the data MCFiles.");
    const bool throws_toys = *options.profc_command || *options.afc_command || (*options.surface_command && options.run_brazil);
    if(use_real_data && data.has_overlap && !mc_overlap && throws_toys)
        fatal("the data carries overlap_matching_vars but the MC does not, so toys cannot reproduce the overlap. Add overlap_matching_vars (and overlap_common if the MC samples only partly coincide) to the MC MCFiles.");
    if(*options.bench_command)
        fatal("scale-test does not support statistical overlap.");

    if(options.projector_config.active())
        log<LOG_WARNING>(L"%1% || Statistical overlap with PROjector: each stage uses the overlap among its own channels, but events shared between the pre-fit and the fitted channels count as exclusive in stage 2 (the constraint and the stage-2 data are not decorrelated).") % __func__;
}

Eigen::VectorXf remap_spline_params(const Eigen::VectorXf &params, size_t nphys,
                                    const std::vector<std::string> &old_names, const std::vector<std::string> &new_names) {
    Eigen::VectorXf out = Eigen::VectorXf::Zero(nphys + new_names.size());
    out.head(nphys) = params.head(nphys);
    for(size_t i = 0; i < new_names.size(); ++i) {
        auto it = std::find(old_names.begin(), old_names.end(), new_names[i]);
        if(it != old_names.end()) out(nphys + i) = params(nphys + std::distance(old_names.begin(), it));
    }
    return out;
}

void empty_bin_check(const PROconfig &config, const PROpt &options, const PROpeller &prop, const PROmodel &model, const PROsyst &systs, const PROdata data, bool use_real_data) {
    Eigen::VectorXf cv_check_params =
        Eigen::VectorXf::Zero(model.nparams + systs.GetNSplines());
    for(size_t i = 0; i < model.nparams; ++i)
        cv_check_params(i) = model.default_val(i);

    PROspec cv_check_spec = FillSpectra(config, prop, systs, model,
                                        cv_check_params, !options.eventbyevent, config.i_prime);
    Eigen::VectorXf collapsed_cv = CollapseMatrix(config, cv_check_spec.Spec(), config.i_prime);

    int n_zero = 0, n_tiny = 0;
    for(Eigen::Index b = 0; b < collapsed_cv.size(); ++b) {
        // Bins outside the fit region (PROjector / future bin-off masks) never enter
        // a chi2, so an empty CV there is not a problem.
        if(!config.IsBinActive(config.i_prime, (size_t)b)) continue;
        if(collapsed_cv(b) <= 0.0f) {
            log<LOG_ERROR>(L"%1% || Default-CV collapsed bin %2% has %3% expected events (<=0). Empty-bin would make CNP/stat covariance singular.") % __func__ % (long)b % collapsed_cv(b);
            ++n_zero;
        } else if(collapsed_cv(b) < 1.0f) {
            log<LOG_WARNING>(L"%1% || Default-CV collapsed bin %2% has %3% expected events (<1). Low-stat region; results in this bin may be unreliable.") % __func__ % (long)b % collapsed_cv(b);
            ++n_tiny;
        }
    }
    if(n_zero > 0) {
        if(!options.force) {
            log<LOG_ERROR>(L"%1% || %2% collapsed CV bins are empty. Aborting. Re-run with --force to override (NOT recommended).") % __func__ % n_zero;
            exit(1);
        }
        log<LOG_WARNING>(L"%1% || %2% collapsed CV bins are empty but --force was set; proceeding at user's risk.") % __func__ % n_zero;
    }
    if(n_tiny > 0)
        log<LOG_WARNING>(L"%1% || %2% collapsed CV bins have <1 expected event.") % __func__ % n_tiny;

    if(use_real_data) {
        int n_nan = 0, n_neg = 0;
        const Eigen::VectorXf &dvec = data.Spec();
        for(Eigen::Index b = 0; b < dvec.size(); ++b) {
            if(std::isnan(dvec(b)) || std::isinf(dvec(b))) {
                log<LOG_ERROR>(L"%1% || Data bin %2% is NaN/inf.") % __func__ % (long)b;
                ++n_nan;
            } else if(dvec(b) < 0.0f) {
                log<LOG_WARNING>(L"%1% || Data bin %2% is negative (%3%).") % __func__ % (long)b % dvec(b);
                ++n_neg;
            }
        }
        if(n_nan > 0 && !options.force) {
            log<LOG_ERROR>(L"%1% || %2% data bins are NaN/inf. Aborting. Re-run with --force to override.") % __func__ % n_nan;
            exit(1);
        }
        (void)n_neg; // Get rid of unused variable warning
    }
}

void set_global_bounds(Eigen::VectorXf &lb, Eigen::VectorXf &ub, std::vector<int> &fixed, const PROconfig &config, const PROpt &options, PROmodel &model, PROsyst &systs, const Eigen::VectorXf &CVParams) {
    log<LOG_INFO>(L"%1% || We are hoping to FIX : %2% ") % __func__ % options.fixed_params;
    for(size_t i = 0; i < model.nparams; ++i) {
                std::string name = model.param_names[i];
                std::string pname = model.pretty_param_names[i];
                if( options.systs_only || std::find(options.fixed_params.begin(), options.fixed_params.end(), pname) != options.fixed_params.end() || std::find(options.fixed_params.begin(), options.fixed_params.end(), name) != options.fixed_params.end()){
                    log<LOG_INFO>(L"%1% || We are FIXING physics parameter %2% (%3%) at value %4% ") % __func__ % i % name.c_str() % CVParams(i);  
                    model.lb(i) = CVParams(i);
                    model.ub(i) = CVParams(i);
                    fixed.at(i)=1;
                }
                lb(i) = model.lb(i);
                ub(i) = model.ub(i);
    }
    for(size_t i = model.nparams; i < model.nparams + systs.GetNSplines(); ++i) {
                const size_t si = i - model.nparams;
                std::string name = systs.spline_names[si];
                std::string pname =config.m_mcgen_variation_plotname_map.at(name);

                if( std::find(options.fixed_params.begin(), options.fixed_params.end(), name) != options.fixed_params.end() || std::find(options.fixed_params.begin(), options.fixed_params.end(), pname) != options.fixed_params.end()){
                    log<LOG_INFO>(L"%1% || We are FIXING syst parameter %2% (%3%) at value %4% ") % __func__ % i % name.c_str() % CVParams(i);
                    systs.spline_hi[si] = CVParams(i);
                    systs.spline_lo[si] = CVParams(i);
                    // Pin the restrict box too: every bound site reads it before spline_lo/hi.
                    systs.spline_restrict_hi[si] = CVParams(i);
                    systs.spline_restrict_lo[si] = CVParams(i);
                    fixed.at(i)=1;
                }
                // Same range profile/surface/FC use: restrict= when given, else the knob range.
                lb(i) = systs.spline_has_restrict[si] ? systs.spline_restrict_lo[si] : systs.spline_lo[si];
                ub(i) = systs.spline_has_restrict[si] ? systs.spline_restrict_hi[si] : systs.spline_hi[si];

    }
    if( (options.fixed_params.size()!=std::accumulate(fixed.begin(), fixed.end(), (size_t)0)) && !options.systs_only ){
            log<LOG_ERROR>(L"%1% || ERROR. The fixed parameters you passed, check they exist? the number of fixed params is not the same as input params.") % __func__;
            log<LOG_ERROR>(L"%1% || ERROR. fixed_params %2% ") % __func__ % options.fixed_params;
            log<LOG_ERROR>(L"%1% || ERROR. global_fixed %2% : sum %3% ") % __func__ % fixed % ((int)std::accumulate(fixed.begin(), fixed.end(), 0)) ;
            exit(EXIT_FAILURE);
    }
}

void print_global_fit_results(float global_fit_chi2, const Eigen::VectorXf &global_fit_result, const PROconfig &config, const PROpt &options, PROmetric &metric) {
    std::ofstream global_fit_out;
    if(global_fit_result.size() > 0) {
        global_fit_out.open(options.final_output_tag+"_global_fit.txt");
        log<LOG_INFO>(L"%1% || ################################################") % __func__;
        log<LOG_INFO>(L"%1% || ########### Global Best Fit Results ############") % __func__;
        log<LOG_INFO>(L"%1% || ################################################") % __func__;
        log<LOG_INFO>(L"%1% || Global Best Fit chi^2: %2%") %__func__ % global_fit_chi2;
        const bool lndet_part = config.m_covariance_options.lndet && !config.m_covariance_options.fixed();
        const float lndet_term = lndet_part ? metric.CovarianceLnDetTerm(global_fit_result) : 0.0f;
        if(lndet_part)
            log<LOG_INFO>(L"%1% || of which ln det M - ln det M(reference): %2%") % __func__ % lndet_term;
        log<LOG_INFO>(L"%1% || at paramters: ") % __func__;

        // chi2 at full float precision: Δχ² is taken against it, and large-χ² fits would lose
        // the decimals at the stream's default 6 significant digits. The header has no " : ",
        // so --cov-reference-file skips it.
        global_fit_out << "Global best fit: chi2 = " << std::setprecision(std::numeric_limits<float>::max_digits10)
                       << global_fit_chi2 << std::setprecision(6);
        if(lndet_part) global_fit_out << " (ln det M - ln det M(reference) = " << lndet_term << ")";
        global_fit_out << "\n";

        bool use_phys = (size_t)global_fit_result.size() == metric.GetModel().nparams + metric.GetSysts().GetNSplines();
        for(long i = 0; i < global_fit_result.size(); i++){

            if(use_phys && i < (long)metric.GetModel().nparams){
                log<LOG_INFO>(L"%1% || %2%  : %3% (log) %4% (nonlog) ") % __func__ % metric.GetModel().pretty_param_names[i].c_str() % global_fit_result(i) % pow(10,global_fit_result(i));
                global_fit_out << metric.GetModel().param_names[i] << " : " << global_fit_result(i) << "\n";
            }else{
                long idx = use_phys ? i - metric.GetModel().nparams : i;
                log<LOG_INFO>(L"%1% || %2%  :  %3% ") % __func__ % config.m_mcgen_variation_plotname_map.at(metric.GetSysts().spline_names[idx]).c_str() % global_fit_result(i);

                global_fit_out <<  config.m_mcgen_variation_plotname_map.at(metric.GetSysts().spline_names[idx])
                    << " : " << global_fit_result(i) << "\n";
            }
        }
        log<LOG_INFO>(L"%1% || ################################################") % __func__;
    }
    if(global_fit_out.is_open()) global_fit_out.close();
}
