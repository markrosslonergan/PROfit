#include "PROsyst.h"
#include "PROparallel.h"
#include "PROcess.h"
#include "PROpeller.h"
#include "PROconfig.h"
#include "PROcreate.h"
#include "PROlog.h"
#include "PROtocall.h"
#include "PROsmooth.h"
#include "PROsplinePrior.h"
#include <Eigen/Eigen>
#include <mutex>
#include <atomic>
#include <thread>
#include <algorithm>
#include <random>
#include <set>
#include <limits>
#include <array>
#include <map>
#include <optional>

namespace PROfit {

    namespace {
        // Square-root factor L (cov = L L^T) of a symmetric PSD covariance: eigenvectors
        // scaled by sqrt(eigenvalue), largest first, columns of dropped modes left zero.
        // Double precision so the cutoff can sit at rounding level: the spectrum spans
        // ~1e-12 of its maximum (MC stat and systematics on low-count bins), which a
        // float-sized cutoff would discard.
        Eigen::MatrixXf PSDSquareRoot(const Eigen::MatrixXf &cov, const char *caller) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cov.cast<double>());
            if(es.info() != Eigen::Success) {
                log<LOG_ERROR>(L"%1% | Eigendecomposition of the covariance failed.") % caller;
                exit(EXIT_FAILURE);
            }
            const Eigen::VectorXd &evals = es.eigenvalues();
            const double tol = evals.size() * std::numeric_limits<double>::epsilon() * evals.maxCoeff();
            log<LOG_DEBUG>(L"%1% | Eigenvalues: %2% ") % caller % evals;

            Eigen::MatrixXf L = Eigen::MatrixXf::Zero(cov.rows(), cov.cols());
            Eigen::Index kept = 0;
            for(Eigen::Index i = evals.size() - 1; i >= 0; --i)
                if(evals(i) > tol)
                    L.col(kept++) = (es.eigenvectors().col(i) * std::sqrt(evals(i))).cast<float>();
            if(kept == 0) {
                log<LOG_ERROR>(L"%1% | All eigenvalues are below tolerance, cannot sample. Blarg.") % caller;
                exit(EXIT_FAILURE);
            }
            log<LOG_DEBUG>(L"%1% | Kept %2% of %3% modes") % caller % kept % evals.size();
            return L;
        }

        // J[m] = integral over [zl, zh] of z^m phi(z) dz, m = 0..6, for the standard normal phi
        // (zl, zh may be infinite): J0 = Phi(zh) - Phi(zl), J1 = phi(zl) - phi(zh),
        // J_m = (m-1) J_{m-2} + zl^{m-1} phi(zl) - zh^{m-1} phi(zh).
        std::array<double, 7> GaussianMoments(double zl, double zh) {
            const double inv_sqrt_2pi = 0.39894228040143267794;
            auto phi = [&](double z) { return std::isinf(z) ? 0.0 : inv_sqrt_2pi * std::exp(-0.5 * z * z); };
            auto edge = [&](double z, int n) { return std::isinf(z) ? 0.0 : std::pow(z, n) * phi(z); };
            std::array<double, 7> J{};
            // erfc of the tail on the same side of 0 keeps J0 accurate far from the centre.
            if(zl >= 0)      J[0] = 0.5 * (std::erfc(zl / M_SQRT2) - std::erfc(zh / M_SQRT2));
            else if(zh <= 0) J[0] = 0.5 * (std::erfc(-zh / M_SQRT2) - std::erfc(-zl / M_SQRT2));
            else             J[0] = 1.0 - 0.5 * std::erfc(zh / M_SQRT2) - 0.5 * std::erfc(-zl / M_SQRT2);
            J[1] = phi(zl) - phi(zh);
            for(int m = 2; m <= 6; ++m) J[m] = (m - 1) * J[m - 2] + edge(zl, m - 1) - edge(zh, m - 1);
            return J;
        }
    }

    std::vector<std::pair<size_t,size_t>> PROsyst::ChannelBlocks(const PROconfig &config, int binning) {
        std::vector<std::pair<size_t,size_t>> blocks;
        size_t global_subchannel_index = 0, global_channel_index = 0;
        for(size_t im = 0; im < config.m_num_modes; ++im)
            for(size_t id = 0; id < config.m_num_detectors; ++id)
                for(size_t ic = 0; ic < config.m_num_channels; ++ic) {
                    const size_t start = config.GetGlobalVariableBinStart(global_subchannel_index, binning);
                    const size_t len = config.m_num_subchannels[ic] * config.GetChannelVariableBins(global_channel_index, binning).NBins();
                    blocks.emplace_back(start, len);
                    global_subchannel_index += config.m_num_subchannels[ic];
                    ++global_channel_index;
                }
        return blocks;
    }

    void PROsyst::ShapeRescaleUniverse(const std::vector<std::pair<size_t,size_t>> &blocks, const Eigen::VectorXf &cv, Eigen::VectorXf &var) {
        for(const auto &[start, len]: blocks) {
            const float sv = var.segment(start, len).sum();
            if(sv == 0.0f || !std::isfinite(sv)) continue;
            var.segment(start, len) *= cv.segment(start, len).sum() / sv;
        }
    }

    Eigen::MatrixXf PROsyst::ShapeProjector(const std::vector<std::pair<size_t,size_t>> &blocks, const Eigen::VectorXf &cv) {
        Eigen::MatrixXf R = Eigen::MatrixXf::Identity(cv.size(), cv.size());
        for(const auto &[start, len]: blocks) {
            const float na = cv.segment(start, len).sum();
            if(na == 0.0f || !std::isfinite(na)) continue;   // empty channel: nothing to project
            // B_ij = N_j / N_a on the block: every row of the block gets the same row vector.
            R.block(start, start, len, len).rowwise() -= (cv.segment(start, len) / na).transpose();
        }
        return R;
    }

    void PROsyst::ProjectCovariancesOntoShape(const PROconfig &config, const Eigen::VectorXf &cv) {
        const Eigen::MatrixXf R = ShapeProjector(ChannelBlocks(config, other_index), cv);
        for(size_t i = 0; i < covmat.size(); ++i) {
            if(covmat[i].rows() != R.rows() || covmat[i].cols() != R.cols()) {
                log<LOG_WARNING>(L"%1% || Covariance %2% is %3%x%4%, expected %5%; not projected onto shape.") % __func__ % i % covmat[i].rows() % covmat[i].cols() % R.rows();
                continue;
            }
            const Eigen::MatrixXf proj = R * covmat[i] * R.transpose();
            covmat[i] = 0.5f * (proj + proj.transpose());
            // The prior-correlation cross terms are indefinite: no correlation matrix.
            const auto cross = syst_map.find(prior_cross_terms_name);
            const bool is_cross = cross != syst_map.end() && cross->second.first == i;
            if(i < corrmat.size() && !is_cross) corrmat[i] = GenerateCorrMatrix(covmat[i]);
        }
        if(covmat.size()) fractional_covariance = SumMatrices();
    }

    std::vector<char> PROsyst::SubchannelScopeMask(const PROconfig &config, int binning, const std::string &pattern) {
        std::vector<char> mask(config.m_num_variable_bins_total[binning], 1);
        if(pattern.empty()) return mask;
        std::fill(mask.begin(), mask.end(), 0);
        const std::vector<std::string> names = MatchNames(config.m_fullnames, pattern, "apply_to_subchannel scope");
        for(const auto &name: names) {
            const size_t is = config.GetSubchannelIndex(name);
            const size_t ic = config.GetLocalChannelIndexFromGlobalSubchannelIndex(is);
            const size_t start = config.GetGlobalVariableBinStart(is, binning);
            const size_t nb = config.m_channel_variable_bins[ic][binning].NBins();
            for(size_t b = 0; b < nb && start + b < mask.size(); ++b) mask[start + b] = 1;
        }
        return mask;
    }

    void PROsyst::ScopeMatrixToSubchannels(const PROconfig &config, int binning, const std::string &pattern, Eigen::MatrixXf &M) {
        if(pattern.empty()) return;
        const std::vector<char> mask = SubchannelScopeMask(config, binning, pattern);
        if((Eigen::Index)mask.size() != M.rows() || M.rows() != M.cols()) {
            log<LOG_WARNING>(L"%1% || apply_to_subchannel='%2%': matrix is %3%x%4% but binning %5% has %6% bins; not scoped.") % __func__ % pattern.c_str() % M.rows() % M.cols() % binning % mask.size();
            return;
        }
        for(size_t b = 0; b < mask.size(); ++b) {
            if(mask[b]) continue;
            M.row((Eigen::Index)b).setZero();
            M.col((Eigen::Index)b).setZero();
        }
    }

    void PROsyst::ScopeSystStructSpectra(const PROconfig &config, const SystStruct &syst, int spectra_binning) {
        if(syst.apply_to_subchannel.empty() || !syst.p_cv || syst.p_multi_spec.empty()) return;
        const int binning = spectra_binning < 0 ? config.i_prime : spectra_binning;
        const std::vector<char> mask = SubchannelScopeMask(config, binning, syst.apply_to_subchannel);
        const Eigen::VectorXf &cv = syst.p_cv->Spec();
        if((size_t)cv.size() != mask.size()) {
            log<LOG_WARNING>(L"%1% || apply_to_subchannel='%2%' for %3%: CV has %4% bins but binning %5% has %6%; spectra not scoped.") % __func__ % syst.apply_to_subchannel.c_str() % syst.systname.c_str() % cv.size() % binning % mask.size();
            return;
        }
        size_t nfixed = 0;
        for(const auto &spec: syst.p_multi_spec) {
            if(!spec || spec->Spec().size() != cv.size()) continue;
            // The spectra live behind shared_ptr: this normalises the caller's struct too.
            Eigen::VectorXf &v = spec->Spec();
            Eigen::VectorXf &e = spec->Error();
            for(size_t b = 0; b < mask.size(); ++b) {
                if(mask[b]) continue;
                if(v((Eigen::Index)b) != cv((Eigen::Index)b)) { v((Eigen::Index)b) = cv((Eigen::Index)b); ++nfixed; }
                if(e.size() == cv.size()) e((Eigen::Index)b) = syst.p_cv->Error()((Eigen::Index)b);
            }
        }
        if(nfixed)
            log<LOG_INFO>(L"%1% || apply_to_subchannel='%2%': reset %3% out-of-scope universe bins of %4% to the CV.") % __func__ % syst.apply_to_subchannel.c_str() % nfixed % syst.systname.c_str();
    }

    void PROsyst::ApplySubchannelScopes(const PROconfig &config, const std::vector<SystStruct> &systs) {
        // name -> pattern: the structs' own field first, then the XML map (covers mcstat,
        // DetVar-built systematics and anything else with no SystStruct field set).
        std::map<std::string, std::string> patterns;
        for(const auto &syst: systs)
            if(!syst.apply_to_subchannel.empty()) patterns[syst.systname] = syst.apply_to_subchannel;
        for(const auto &[name, pattern]: config.m_mcgen_variation_apply_to_subchannel)
            if(!pattern.empty() && !patterns.count(name)) patterns[name] = pattern;
        if(patterns.empty()) return;

        // Children synthesized by covariance_to_spline / external_covariance_to_spline /
        // PROjector (`_decomp_knob_i`, `_resid_cov`) and binned_unconstrained (`_bin<j>`)
        // inherit the parent's scope (idempotent where the child was built scoped already).
        auto lookup = [&](const std::string &name) -> std::string {
            auto it = patterns.find(name);
            if(it != patterns.end()) return it->second;
            for(const char *suffix: {"_decomp_knob_", "_resid_cov", "_bin"}) {
                const size_t pos = name.rfind(suffix);
                if(pos != std::string::npos) {
                    auto pit = patterns.find(name.substr(0, pos));
                    if(pit != patterns.end()) return pit->second;
                }
            }
            return std::string();
        };

        size_t n_splines_scoped = 0, n_covs_scoped = 0;
        for(size_t j = 0; j < splines.size(); ++j) {
            const std::string pattern = lookup(spline_names[j]);
            if(pattern.empty()) continue;
            const int binning = j < spline_binnings.size() && spline_binnings[j] >= 0 ? spline_binnings[j] : other_index;
            const std::vector<char> mask = SubchannelScopeMask(config, binning, pattern);
            Spline &sp = splines[j];
            if((size_t)sp.bins != mask.size()) {
                log<LOG_WARNING>(L"%1% || apply_to_subchannel='%2%': spline %3% has %4% bins but binning %5% has %6%; not scoped.") % __func__ % pattern.c_str() % spline_names[j].c_str() % sp.bins % binning % mask.size();
                continue;
            }
            for(int b = 0; b < sp.bins; ++b) {
                if(mask[(size_t)b]) continue;
                for(int s = 0; s < sp.segments_per_bin; ++s) {
                    SplineSegment &seg = sp.segments[(size_t)(b * sp.segments_per_bin + s)];
                    seg.coeffs = {1.0f, 0.0f, 0.0f, 0.0f};   // exactly flat at 1: no response
                }
            }
            ++n_splines_scoped;
        }
        // Walk syst_map, not covar_names: the mcstat covariance is registered in
        // syst_map/covmat only (never in covar_names), and it must be scoped too.
        for(const auto &[name, entry]: syst_map) {
            if(entry.second != SystType::Covariance || entry.first >= covmat.size()) continue;
            const std::string pattern = lookup(name);
            if(pattern.empty()) continue;
            const size_t idx = entry.first;
            ScopeMatrixToSubchannels(config, other_index, pattern, covmat[idx]);
            if(idx < corrmat.size()) corrmat[idx] = GenerateCorrMatrix(covmat[idx]);
            ++n_covs_scoped;
        }
        log<LOG_INFO>(L"%1% || apply_to_subchannel post-build scope applied to %2% spline(s) and %3% covariance matrix(es) for variable %4%.") % __func__ % n_splines_scoped % n_covs_scoped % other_index;
    }

    PROsyst::PROsyst( const PROpeller &prop, const PROconfig &config, const std::vector<SystStruct>& systs, bool shapeonly, int other_index, const PROmodel* model, const Eigen::VectorXf* params) : other_index(other_index) {
        // Names index syst_map, priors and --fix: a repeat would silently become two parameters.
        std::set<std::string> seen_names;
        for(const auto &syst : systs) {
            if(!seen_names.insert(syst.systname).second) {
                log<LOG_ERROR>(L"%1% || ERROR: systematic '%2%' was built twice; each name must be exactly one systematic.") % __func__ % syst.systname.c_str();
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            // process leaves a carried-only variable's copies empty (PROcess_CAFAna).
            if(syst.HasEventSpectra() && !syst.p_cv) {
                log<LOG_ERROR>(L"%1% || ERROR: systematic '%2%' has no spectra in variable %3%: that variable was carried-only (not fitted, plotted or a systematic binning) when the _syst.bin cache was written. Run the process subcommand to rebuild it.")
                    % __func__ % syst.systname.c_str() % other_index;
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
        }
        shape_only = shapeonly;
        std::vector<const SystStruct*> cross_systs;  // need every member spline built first: second pass below
        if(shape_only) {
            // The systematics themselves stay physical: the metric's per-channel rescale and
            // its evaluation-time projector (ShapeProjectorCollapsed) do shape-only. Here we
            // only need per-channel blocks and a nominal to project covariances onto shape
            // BEFORE they are decomposed into spline knobs (FillSplinesFromCovarianceMatrix).
            std::set<int> binnings{other_index};
            for(const auto &syst: systs) if(syst.binning >= 0) binnings.insert(syst.binning);
            for(int b: binnings) {
                shape_blocks[b] = ChannelBlocks(config, b);
                const Eigen::Index nb = config.m_num_variable_bins_total[b];
                Eigen::VectorXf nominal;
                // The physical null prediction: every event (incl. incl_systematics="false"
                // subchannels such as cosmics) at the model's default oscillation. A systematic's
                // p_cv is not a substitute: it omits those subchannels and weights model_rule!=0
                // samples at P=1.
                if(model) nominal = FillSpectra(config, prop, PROsyst(), *model, model->default_val, true, b).Spec();
                if(nominal.size() != nb) {
                    PROspecAccumulator sums(nb, /*with_errors=*/false);
                    if(b < (int)prop.variable_bin_indices.size())
                        for(size_t ev = 0; ev < prop.NEvent(); ++ev) {
                            const int bin = prop.variable_bin_indices[b][ev];
                            if(bin >= 0 && bin < nb) sums.Fill(bin, prop.added_weights[ev]);
                        }
                    nominal = sums.sumw.cast<float>();
                }
                shape_nominal[b] = nominal;
            }
            log<LOG_INFO>(L"%1% || Shape-only mode (variable %2%, %3% channel blocks): systematics are kept physical; covariances are projected onto per-channel shape only before spline decomposition.") % __func__ % other_index % shape_blocks.at(other_index).size();
        }
        // Pass 1 (serial): the steps that touch shared state. ScopeSystStructSpectra writes the
        // structs' spectra (shared_ptr) and the external matrices are read with ROOT.
        std::vector<Eigen::MatrixXf> external(systs.size());
        for(size_t k = 0; k < systs.size(); ++k) {
            const SystStruct &syst = systs[k];
            // Layer 2 of apply_to_subchannel (see PROsyst.h): make the input spectra exactly
            // CV outside the scope before anything is derived from them. Idempotent on
            // structs PROcreate already CV-filled; the only real work is for DetVar/HistVar
            // structs and any other producer that does not know about the pattern.
            ScopeSystStructSpectra(config, syst, syst.mode == "covariance" ? other_index : syst.binning);
            if((syst.mode == "external_covariance" && other_index == syst.binning) || syst.mode == "external_covariance_to_spline")
                external[k] = LoadExternalFractionalCovariance(config, syst);
        }

        // Pass 2 (parallel, -n threads): each systematic's matrix work into its own slot, computed
        // whole by one thread, so the result does not depend on the thread count. Registration
        // (indices, names, logs, the config writes of PropagateDerivedNames) stays serial below.
        struct UniformParent {
            std::string parent, pattern;
            SystStruct local;
            std::pair<float, float> box;
            std::vector<std::string> source_names;
            Eigen::Index nrows = 0;
            CovSplineDecomp decomp;
        };
        std::vector<UniformParent> uniform_parents;
        for(const auto &[parent, pattern] : config.m_mcgen_variation_sources) {
            UniformParent up{parent, pattern, SystStruct(parent, 0), config.m_mcgen_variation_restrict.at(parent), {}, 0, {}};
            up.local.binning = other_index;
            up.local.num_decomp_knobs = config.m_mcgen_variation_num_decomp_knobs.at(parent);
            auto rc = config.m_mcgen_variation_include_resid_cov.find(parent);
            if(rc != config.m_mcgen_variation_include_resid_cov.end()) up.local.include_resid_cov = rc->second;
            uniform_parents.push_back(std::move(up));
        }
        std::vector<std::pair<Eigen::MatrixXf, Eigen::MatrixXf>> covs(systs.size());
        std::vector<CovSplineDecomp> decomps(systs.size());
        std::vector<size_t> heavy;   // uniform parents (indices past systs) first: they take longest
        for(size_t p = 0; p < uniform_parents.size(); ++p) heavy.push_back(systs.size() + p);
        for(size_t k = 0; k < systs.size(); ++k) {
            const std::string &m = systs[k].mode;
            if((m == "covariance" && !config.m_mcgen_variation_source_parent.count(systs[k].systname))
               || m == "covariance_to_spline" || m == "external_covariance_to_spline") heavy.push_back(k);
        }
        parallel_for(heavy.size(), spline2cov_nthreads, [&](size_t t) {
            const size_t k = heavy[t];
            if(k >= systs.size()) {
                // covariance_to_spline_uniform: sum the fractional covariances of the source entries
                // (the same matrices CreateMatrix would have built, inflate included) and decompose
                // the sum in THIS PROsyst's bin space (other_index), so the free modes are the ones
                // the chi2 sees.
                UniformParent &up = uniform_parents[k - systs.size()];
                Eigen::MatrixXf summed;
                for(const auto &s_src : systs) {
                    if(s_src.mode != "covariance") continue;
                    auto it = config.m_mcgen_variation_source_parent.find(s_src.systname);
                    if(it == config.m_mcgen_variation_source_parent.end() || it->second != up.parent) continue;
                    Eigen::MatrixXf m = PROsyst::GenerateFracCovarMatrix(s_src) * (s_src.inflate * s_src.inflate);
                    if(up.source_names.empty()) summed = m; else summed += m;
                    up.source_names.push_back(s_src.systname);
                }
                up.nrows = summed.rows();
                if(!up.source_names.empty()) up.decomp = DecomposeCovarianceForSplines(std::move(summed), up.local);
                return;
            }
            const SystStruct &syst = systs[k];
            if(syst.mode == "covariance") covs[k] = PROsyst::GenerateCovarMatrices(syst);
            else if(syst.mode == "covariance_to_spline") decomps[k] = DecomposeCovarianceForSplines(PROsyst::GenerateFracCovarMatrix(syst), syst);
            else decomps[k] = DecomposeCovarianceForSplines(std::move(external[k]), syst);
        });

        // Pass 3 (serial, original order): register everything.
        for(size_t k = 0; k < systs.size(); ++k) {
            const SystStruct &syst = systs[k];
            log<LOG_DEBUG>(L"%1% || syst mode: %2%") % __func__ % syst.mode.c_str();
            if(syst.mode == "spline" || syst.mode == "norm" || syst.mode == "hist1d" || syst.mode == "hist2d" || syst.mode == "explicit_spline") {
                bool unmirrored = config.m_mcgen_variation_unmirrored.find(syst.systname) != config.m_mcgen_variation_unmirrored.end();
                FillSpline(config, syst, unmirrored);
                bool is_flux = config.has_flux_tag(syst.systname);
                spline_is_pre_migration.push_back(is_flux);
                log<LOG_DEBUG>(L"%1% || Spline '%2%' classified as %3%") % __func__ % syst.systname.c_str()
                    % (is_flux ? "pre-migration (flux)" : "post-migration");
                spline_prior_types.back() = config.GetSplinePriorType(syst.systname);
                ++n_splines;
            } else if(syst.mode == "spline_cross_quad") {
                cross_systs.push_back(&syst);
            } else if(syst.mode == "binned_unconstrained") {
                FillBinnedUnconstrainedSplines(config, syst);
            } else if(syst.mode == "spline_to_covariance") {
                if(model == nullptr){
                    log<LOG_ERROR>(L"%1% || spline_to_covariance requires a PROmodel to use spline2cov. "
                        L"Construct PROsyst with a model (and optional params).") % __func__;
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);
                }
                // Build spline first, then convert to covariance matrix
                bool unmirrored = config.m_mcgen_variation_unmirrored.find(syst.systname) != config.m_mcgen_variation_unmirrored.end();
                FillSpline(config, syst, unmirrored);
                size_t spline_idx = splines.size() - 1;

                // Build temporary priors/centers for the current spline list (including the
                // just-added spline) needed by spline2cov. Use locals so we don't clobber the
                // member variables, which are properly initialised after the full syst loop.
                Eigen::VectorXf tmp_priors  = Eigen::VectorXf::Constant(splines.size(), 1);
                Eigen::VectorXf tmp_centers = Eigen::VectorXf::Constant(splines.size(), 0);
                for(const auto &[name, prior]: config.m_mcgen_variation_prior) {
                    auto it = std::find(spline_names.begin(), spline_names.end(), name);
                    if(it != std::end(spline_names)) {
                        size_t idx = std::distance(std::begin(spline_names), it);
                        tmp_priors(idx) = prior;
                    }
                }
                for(const auto &[name, center]: config.m_mcgen_variation_prior_centers) {
                    auto it = std::find(spline_names.begin(), spline_names.end(), name);
                    if(it != std::end(spline_names)) {
                        size_t idx = std::distance(std::begin(spline_names), it);
                        tmp_centers(idx) = center;
                    }
                }
                // Temporarily assign so that spline2cov (via FillSplineRandomThrow) sees
                // the correct priors, then restore the saved state afterwards.
                Eigen::VectorXf saved_priors  = spline_priors;
                Eigen::VectorXf saved_centers = spline_centers;
                spline_priors  = tmp_priors;
                spline_centers = tmp_centers;

                Eigen::VectorXf cvparams;
                if(params != nullptr){
                    cvparams = *params;
                }else{
                    cvparams = Eigen::VectorXf::Zero(model->nparams + splines.size());
                    cvparams.segment(0, model->nparams) = model->default_val;
                }

                log<LOG_INFO>(L"%1% || Converting spline '%2%' to covariance matrix using spline2cov") % __func__ % syst.systname.c_str();
                // Disjoint seed range per converted spline (spline2cov draws spline2cov_throws throws from seed).
                Eigen::MatrixXf frac_cov = spline2cov(spline_idx, config, prop, *model, cvparams, 42u + (uint32_t)(spline_idx * spline2cov_throws));
                spline_priors  = saved_priors;
                spline_centers = saved_centers;
                Eigen::MatrixXf corr = GenerateCorrMatrix(frac_cov);

                // Remove the spline (it was the last one appended by FillSpline)
                syst_map.erase(syst.systname);
                splines.pop_back();
                spline_names.pop_back();
                spline_lo.pop_back();
                spline_hi.pop_back();
                spline_has_restrict.pop_back();
                spline_restrict_lo.pop_back();
                spline_restrict_hi.pop_back();
                spline_binnings.pop_back();
                spline_prior_types.pop_back();

                // Store as covariance instead
                syst_map[syst.systname] = {covmat.size(), SystType::Covariance};
                covmat.push_back(frac_cov);
                corrmat.push_back(corr);
                covar_names.push_back(syst.systname);
                ++n_covar;
            } else if(syst.mode == "covariance") {
                if(config.m_mcgen_variation_source_parent.count(syst.systname)) {
                    // Summed and decomposed by a covariance_to_spline_uniform entry below; never a
                    // covariance of its own.
                    log<LOG_DEBUG>(L"%1% || covariance '%2%' is a source of '%3%'; not built separately") % __func__ % syst.systname.c_str() % config.m_mcgen_variation_source_parent.at(syst.systname).c_str();
                    continue;
                }
                RegisterMatrix(syst, std::move(covs[k]));
                covar_names.push_back(syst.systname);
                ++n_covar;
            } else if(syst.mode == "covariance_to_spline") {
                size_t n_before = splines.size();
                size_t n_covar_before = covar_names.size();
                RegisterCovarianceSplines(std::move(decomps[k]), syst, SplinePriorType::Gaussian, -3.0f, 3.0f);
                size_t n_after = splines.size();

                // Each synthesized decomposition knob inherits the parent systematic's
                // pre/post-migration classification.  A flux covariance decomposed into knobs
                // gives all-flux (pre-migration) knobs; this keeps spline_is_pre_migration the
                // same length as splines, so FillSpectra's has_pre_mig_info check stays true.
                bool is_flux = config.has_flux_tag(syst.systname);
                for(size_t si = n_before; si < n_after; ++si)
                    spline_is_pre_migration.push_back(is_flux);
                PropagateDerivedNames(config, syst.systname, n_before, n_covar_before);
            }else if(syst.mode == "flat"){
                this->CreateFlatMatrix(config, syst);
                covar_names.push_back(syst.systname);
                ++n_covar;
            }else if(syst.mode == "norm_to_covariance"){
                this->CreateNormMatrix(config, syst);
                covar_names.push_back(syst.systname);
                ++n_covar;
            }else if(syst.mode == "external_covariance"){
                if(other_index == syst.binning){
                    //external covariances are only created for specific binning
                    RegisterExternalCovariance(syst, std::move(external[k]));
                    covar_names.push_back(syst.systname);
                    ++n_covar;
                }
            }else if(syst.mode == "external_covariance_to_spline"){
                // Like covariance_to_spline, but the fractional covariance is read from an
                // external TMatrixD instead of being built from MC universes. Splines are added
                // unconditionally (keyed to syst.binning), matching covariance_to_spline.
                size_t n_before = splines.size();
                size_t n_covar_before = covar_names.size();
                RegisterCovarianceSplines(std::move(decomps[k]), syst, SplinePriorType::Gaussian, -3.0f, 3.0f);
                size_t n_after = splines.size();

                // Synthesized knobs inherit the parent's pre/post-migration classification,
                // keeping spline_is_pre_migration the same length as splines (see the
                // covariance_to_spline branch above).
                bool is_flux_ext = config.has_flux_tag(syst.systname);
                for(size_t si = n_before; si < n_after; ++si)
                    spline_is_pre_migration.push_back(is_flux_ext);
                PropagateDerivedNames(config, syst.systname, n_before, n_covar_before);
            }
        }

        for(auto &up : uniform_parents) {
            if(up.source_names.empty()) {
                log<LOG_ERROR>(L"%1% || covariance_to_spline_uniform systematic '%2%': none of its sources ('%3%') are present in this PROsyst (variable %4%).")
                    % __func__ % up.parent.c_str() % up.pattern.c_str() % other_index;
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            log<LOG_INFO>(L"%1% || covariance_to_spline_uniform systematic '%2%': decomposing the sum of %3% covariance entries %4% (%5%x%5%, variable %6%)")
                % __func__ % up.parent.c_str() % up.source_names.size() % up.source_names % up.nrows % other_index;
            const size_t n_before = splines.size();
            const size_t n_covar_before = covar_names.size();
            RegisterCovarianceSplines(std::move(up.decomp), up.local, SplinePriorType::Uniform, up.box.first, up.box.second);
            const bool is_flux = config.has_flux_tag(up.parent);
            for(size_t si = n_before; si < splines.size(); ++si)
                spline_is_pre_migration.push_back(is_flux);
            PropagateDerivedNames(config, up.parent, n_before, n_covar_before);
        }

        quadratic_group_of.assign(splines.size(), -1);
        for(const SystStruct *cs : cross_systs) FillSplineCrossQuad(*cs, config);

        spline_priors = Eigen::VectorXf::Constant(n_splines, 1);
        spline_centers = Eigen::VectorXf::Constant(n_splines, 0);
        for(const auto &[name, prior]: config.m_mcgen_variation_prior) {
            auto it = std::find(spline_names.begin(), spline_names.end(), name);
            if(it != std::end(spline_names)) {
                size_t idx = std::distance(std::begin(spline_names), it);
                spline_priors(idx) = prior;
            }
        }
        for(const auto &[name, center]: config.m_mcgen_variation_prior_centers) {
            auto it = std::find(spline_names.begin(), spline_names.end(), name);
            if(it != std::end(spline_names)) {
                size_t idx = std::distance(std::begin(spline_names), it);
                spline_centers(idx) = center;
            }
        }



        if(config.m_use_mcstats){
            Eigen::MatrixXf fractional_mcstat_cov =  prop.variable_mc_stat_err[other_index].array().square().inverse().matrix().asDiagonal();
            toFiniteMatrix(fractional_mcstat_cov);
            Eigen::MatrixXf mcstat_corr = GenerateCorrMatrix(fractional_mcstat_cov);
            // Register under the systematic's XML name (like every other covariance at
            // syst_map[syst.systname] above) so downstream tag/plotname lookups match its key.
            syst_map[config.m_mcstat_systname] = {covmat.size(), SystType::Covariance};
            covmat.push_back(fractional_mcstat_cov);
            corrmat.push_back(mcstat_corr);
            ++n_covar;
        }

        // Layer 2 of apply_to_subchannel, matrix/spline side: flat, norm_to_covariance,
        // external covariances, mcstat, cov->spline children — every type, uniformly.
        ApplySubchannelScopes(config, systs);

        if(covmat.size()==0){
            int nbins =  config.m_num_variable_bins_total[other_index];
            Eigen::MatrixXf fracM = Eigen::MatrixXf::Zero(nbins, nbins);
            covmat.push_back(fracM);
        }

        log<LOG_INFO>(L"%1% || SumMatrix for index %2% ") % __func__ % other_index;
        fractional_covariance = this->SumMatrices();
        log<LOG_INFO>(L"%1% || SumMatrix for index %2% DONE ") % __func__ % other_index;
    }

    PROsyst PROsyst::subset(const std::vector<std::string> &systs) const {
        PROsyst ret;
        log<LOG_DEBUG>(L"%1% | Creating a subset with a list of %2% systematics.") % __func__ % systs.size();
        Eigen::VectorXf tmp_priors = spline_priors;
        Eigen::VectorXf tmp_centers = spline_centers;
        std::vector<int> new_index(splines.size(), -1);
        for(const std::string &name: systs) {
            log<LOG_DEBUG>(L"%1% | Looking up systematic %2% from subset list.") % __func__ % name.c_str();
            const auto &[idx, stype] = syst_map.at(name);
            log<LOG_DEBUG>(L"%1% | idx %2% ") % __func__ % idx ;

            switch(stype) {
                case SystType::Spline:
                    {
                        new_index[idx] = (int)ret.splines.size();
                        ret.syst_map[name] = std::make_pair(ret.splines.size(), SystType::Spline);
                        ret.spline_names.push_back(name);
                        Spline spline_copy;//Create explicit deep copy of the Spline
                        spline_copy.bins = splines[idx].bins;
                        spline_copy.segments_per_bin = splines[idx].segments_per_bin;
                        spline_copy.segments = splines[idx].segments;  // vector copy
                        spline_copy.knot_hi = splines[idx].knot_hi;
                        ret.splines.push_back(std::move(spline_copy));
                        ret.spline_hi.push_back(spline_hi[idx]);
                        ret.spline_lo.push_back(spline_lo[idx]);
                        ret.spline_has_restrict.push_back(spline_has_restrict[idx]);
                        ret.spline_restrict_lo.push_back(spline_restrict_lo[idx]);
                        ret.spline_restrict_hi.push_back(spline_restrict_hi[idx]);
                        ret.spline_binnings.push_back(spline_binnings[idx]);
                        ret.spline_prior_types.push_back(spline_prior_types[idx]);
                        if(idx < spline_is_pre_migration.size())
                            ret.spline_is_pre_migration.push_back(spline_is_pre_migration[idx]);
                        tmp_priors(ret.n_splines) = spline_priors(idx);
                        tmp_centers(ret.n_splines) = spline_centers(idx);
                        ++ret.n_splines;
                        break;
                    }
                case SystType::Covariance:
                    ret.syst_map[name] = std::make_pair(ret.covmat.size(), SystType::Covariance);
                    ret.covar_names.push_back(name);
                    ret.covmat.push_back(covmat[idx]);
                    ret.corrmat.push_back(corrmat[idx]);
                    ++ret.n_covar;
                    break;
                default:
                    log<LOG_ERROR>(L"%1% || Unrecognized syst type %2% for syst %3%.") % __func__ % static_cast<int>(stype) % name.c_str();
                    break;
            }
        }
        ret.spline_priors = tmp_priors.segment(0, ret.n_splines);
        ret.spline_centers = tmp_centers.segment(0, ret.n_splines);
        ret.fractional_covariance = ret.covmat.size() ? ret.SumMatrices()
            : Eigen::MatrixXf::Constant(fractional_covariance.rows(), fractional_covariance.cols(), 0.0f);
        ret.other_index = other_index;
        ret.shape_only = shape_only;
        ret.cov2spline_debug_info = cov2spline_debug_info;
        CopyQuadraticGroups(ret, new_index);
        log<LOG_DEBUG>(L"%1% | Done Subset.") % __func__ ;
        return ret;
    }

    PROsyst PROsyst::excluding(const std::vector<std::string> &systs) const {
        PROsyst ret;
        Eigen::VectorXf tmp_priors = spline_priors;
        Eigen::VectorXf tmp_centers = spline_centers;
        // Iterate in the ORIGINAL spline/covariance order, not syst_map's
        // alphabetical order: spline position defines the parameter-vector
        // layout, so a reordered copy would silently misalign any parameter or
        // seed vector built against this object.
        std::vector<int> new_index(splines.size(), -1);
        for(size_t idx = 0; idx < spline_names.size(); ++idx) {
            const std::string &name = spline_names[idx];
            if(std::find(systs.begin(), systs.end(), name) != systs.end()) continue;
            new_index[idx] = (int)ret.splines.size();
            ret.syst_map[name] = std::make_pair(ret.splines.size(), SystType::Spline);
            ret.spline_names.push_back(name);
            Spline spline_copy;//Create explicit deep copy of the Spline
            spline_copy.bins = splines[idx].bins;
            spline_copy.segments_per_bin = splines[idx].segments_per_bin;
            spline_copy.segments = splines[idx].segments;  // vector copy
            spline_copy.knot_hi = splines[idx].knot_hi;
            ret.splines.push_back(std::move(spline_copy));
            ret.spline_hi.push_back(spline_hi[idx]);
            ret.spline_lo.push_back(spline_lo[idx]);
            ret.spline_has_restrict.push_back(spline_has_restrict[idx]);
            ret.spline_restrict_lo.push_back(spline_restrict_lo[idx]);
            ret.spline_restrict_hi.push_back(spline_restrict_hi[idx]);
            ret.spline_binnings.push_back(spline_binnings[idx]);
            ret.spline_prior_types.push_back(spline_prior_types[idx]);
            if(idx < spline_is_pre_migration.size())
                ret.spline_is_pre_migration.push_back(spline_is_pre_migration[idx]);
            tmp_priors(ret.n_splines) = spline_priors(idx);
            tmp_centers(ret.n_splines) = spline_centers(idx);
            ++ret.n_splines;
        }
        for(size_t idx = 0; idx < covar_names.size(); ++idx) {
            const std::string &name = covar_names[idx];
            if(std::find(systs.begin(), systs.end(), name) != systs.end()) continue;
            ret.syst_map[name] = std::make_pair(ret.covmat.size(), SystType::Covariance);
            ret.covar_names.push_back(name);
            ret.covmat.push_back(covmat[idx]);
            ret.corrmat.push_back(corrmat[idx]);
            ++ret.n_covar;
        }
        // Covariances registered only in syst_map (the mcstat matrix, never in covar_names)
        // are kept unless named explicitly. Appended last, as in the ctor, so the summation
        // order of fractional_covariance is unchanged.
        for(const auto &[name, entry]: syst_map) {
            if(entry.second != SystType::Covariance) continue;
            if(std::find(covar_names.begin(), covar_names.end(), name) != covar_names.end()) continue;
            if(std::find(systs.begin(), systs.end(), name) != systs.end()) continue;
            ret.syst_map[name] = std::make_pair(ret.covmat.size(), SystType::Covariance);
            ret.covmat.push_back(covmat[entry.first]);
            ret.corrmat.push_back(corrmat[entry.first]);
            ++ret.n_covar;
        }
        ret.spline_priors = tmp_priors.segment(0, ret.n_splines);
        ret.spline_centers = tmp_centers.segment(0, ret.n_splines);
        ret.fractional_covariance = ret.covmat.size() ? ret.SumMatrices()
            : Eigen::MatrixXf::Constant(fractional_covariance.rows(), fractional_covariance.cols(), 0.0f);
        ret.other_index = other_index;
        ret.shape_only = shape_only;
        ret.cov2spline_debug_info = cov2spline_debug_info;
        CopyQuadraticGroups(ret, new_index);
        return ret;
    }

    PROsyst PROsyst::allsplines2cov(const PROconfig &config, const PROpeller &prop, const PROmodel &model, const Eigen::VectorXf &params, uint32_t seed) const {
        PROsyst ret;
        for(const auto &[name, spair]: syst_map) {

            const auto &[idx, stype] = spair;
            switch(stype) {
                case SystType::Spline: {
                                           ret.syst_map[name] = std::make_pair(ret.covmat.size(), SystType::Covariance);
                                           ret.covar_names.push_back(name);
                                           // Disjoint seed range per spline (spline2cov draws spline2cov_throws throws from seed).
                                           Eigen::MatrixXf cov = spline2cov(idx, config, prop, model,params, seed + (uint32_t)(idx * spline2cov_throws));
                                           Eigen::MatrixXf cor = GenerateCorrMatrix(cov);
                                           ret.covmat.push_back(cov);
                                           ret.corrmat.push_back(cor);
                                           ++ret.n_covar;
                                       } break;
                case SystType::Covariance:
                                       ret.syst_map[name] = std::make_pair(ret.covmat.size(), SystType::Covariance);
                                       ret.covar_names.push_back(name);
                                       ret.covmat.push_back(covmat[idx]);
                                       ret.corrmat.push_back(corrmat[idx]);
                                       ++ret.n_covar;
                                       break;
                default:
                                       log<LOG_ERROR>(L"%1% || Unrecognized syst type %2% for syst %3%.") % __func__ % static_cast<int>(stype) % name.c_str();
                                       break;
            }
        }
        // Correlated spline priors: the per-spline matrices above are each spline's marginal
        // contribution; the covariance between correlated pairs goes in one extra entry. It is
        // indefinite, so it stays out of covar_names (no per-systematic page or breakdown curve)
        // but enters fractional_covariance, i.e. the totals and the chi^2 labels.
        const Eigen::MatrixXf cross = PriorCorrelationCrossTerms(config, prop, model, params, seed);
        if(cross.size()) {
            ret.syst_map[prior_cross_terms_name] = std::make_pair(ret.covmat.size(), SystType::Covariance);
            ret.covmat.push_back(cross);
            ret.corrmat.push_back(Eigen::MatrixXf::Zero(cross.rows(), cross.cols()));
            ++ret.n_covar;
        }
        ret.fractional_covariance = ret.covmat.size() ? ret.SumMatrices()
            : Eigen::MatrixXf::Constant(fractional_covariance.rows(), fractional_covariance.cols(), 0.0f);
        ret.other_index = other_index;
        ret.shape_only = shape_only;
        return ret;
    }

    std::optional<PROsyst::ShiftExpansion> PROsyst::shiftExpansion(int spline, const PROconfig &config, const PROpeller &prop, const PROmodel &model, const Eigen::VectorXf &params) const {
        // Closed form: binned FillSpectra is (H_combined * probs) times a per-bin product of spline
        // factors, so throwing this spline alone to x gives throw(k) = cv(k) f_k(x) / f_k(x0), and
        // the fractional shift is u_k = 1 - f_k(x)/f_k(x0), x = centre + prior z. f_k is a cubic in x
        // between consecutive knots (the end segments extrapolate), so on each interval u = E_i
        // [1 z z^2 z^3]^T with E_i every bin's cubic in z. Not for get_counts models (flux splines
        // act before the decay migration) or quadratic-group members (a member's throw changes the
        // group's shared factor).
        const bool in_group = spline < (int)quadratic_group_of.size() && quadratic_group_of[spline] >= 0;
        bool exact = !model.uses_get_counts() && !in_group;
        if(!exact) return std::nullopt;

        const size_t nb = config.m_num_variable_bins_total[other_index];
        const size_t sb = (size_t)spline_binnings[spline];
        Eigen::VectorXf unweighted;
        if(sb != (size_t)other_index) unweighted = prop.variable_hist_storage.UnweightedColSum(sb, other_index);
        // This spline's per-bin factor at knob value t, built as in FillSpectra.
        auto factor = [&](float t) {
            Eigen::VectorXf f = Eigen::VectorXf::Ones(nb);
            if(sb == (size_t)other_index) {
                for(size_t k = 0; k < nb; ++k) f(k) = GetSplineShift(spline, t, k);
            } else {
                const size_t ns = config.m_num_variable_bins_total[sb];
                Eigen::VectorXf sh(ns);
                for(size_t j = 0; j < ns; ++j) sh(j) = GetSplineShift(spline, t, j);
                const Eigen::VectorXf w = prop.variable_hist_storage.WeightedColSum(sb, other_index, sh);
                for(size_t k = 0; k < nb; ++k) if(unweighted(k) > 0) f(k) = w(k) / unweighted(k);
            }
            return f;
        };
        const Eigen::VectorXf f0 = factor(params(model.nparams + spline));
        if(!f0.allFinite() || (f0.array() == 0.0f).any()) {
            log<LOG_DEBUG>(L"%1% || %2%: zero/non-finite factor at the CV value, using throws") % __func__ % spline_names[spline].c_str();
            return std::nullopt;   // cannot divide this spline out of cv
        }

        ShiftExpansion ex;
        const Spline &sp = splines[spline];
        const double mu = spline_centers(spline);
        const double sigma = std::abs((double)spline_priors(spline));
        const Eigen::VectorXd f0d = f0.cast<double>();
        if(sigma == 0.0) {   // no spread: every throw sits at the centre
            ex.point = true;
            ex.u0 = Eigen::VectorXd::Ones(nb) - factor((float)mu).cast<double>().cwiseQuotient(f0d);
            return ex;
        }
        Eigen::MatrixXd H;   // (bins of sb) x (bins of other_index), as WeightedColSum uses it
        Eigen::VectorXd Hsum;
        if(sb != (size_t)other_index) {
            H = Eigen::MatrixXf(prop.variable_hist_storage(sb, other_index)).cast<double>();
            Hsum = H.colwise().sum().transpose();
        }
        std::vector<float> knots;
        for(const auto &seg : sp.segments) knots.push_back(seg.knot);
        std::sort(knots.begin(), knots.end());
        knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
        const double inf = std::numeric_limits<double>::infinity();
        const double binom[4][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1}};
        Eigen::MatrixXd P(sp.bins, 4), G(nb, 4);
        for(size_t i = 0; i <= knots.size(); ++i) {
            // Interval i is (-inf, k_0), [k_{i-1}, k_i), ..., [k_last, inf); GetSplineShift picks
            // the same segment everywhere inside it, so find that segment from one point.
            const double xl = i == 0 ? -inf : knots[i - 1];
            const double xh = i == knots.size() ? inf : knots[i];
            const float probe = i == 0 ? knots[0] - 1.0f : (i == knots.size() ? knots.back() + 1.0f : 0.5f * (knots[i - 1] + knots[i]));
            for(int j = 0; j < sp.bins; ++j) {
                const SplineSegment *segs = &sp.segments[(size_t)j * sp.segments_per_bin];
                const SplineSegment *end = segs + sp.segments_per_bin;
                const SplineSegment *seg = std::upper_bound(segs, end, probe, [](float x, const SplineSegment &q) { return x < q.knot; });
                if(seg != segs) --seg;
                const float hi = seg + 1 < end ? seg[1].knot : sp.knot_hi;
                const double w = (float)(hi - seg->knot);
                const double a = (mu - seg->knot) / w, b = sigma / w;   // segment variable t = a + b z
                P.row(j).setZero();
                for(int pw = 0; pw < 4; ++pw)
                    for(int q = 0; q <= pw; ++q)
                        P(j, q) += seg->coeffs[pw] * binom[pw][q] * std::pow(a, pw - q) * std::pow(b, q);
            }
            if(sb == (size_t)other_index) {
                G = P;
            } else {
                G = H.transpose() * P;
                for(size_t k = 0; k < nb; ++k) {
                    if(unweighted(k) > 0) G.row(k) /= Hsum(k);
                    else G.row(k) << 1.0, 0.0, 0.0, 0.0;
                }
            }
            Eigen::MatrixXd E = -(f0d.cwiseInverse().asDiagonal() * G);   // u_k = 1 - g_k / g_k(x0)
            E.col(0).array() += 1.0;
            ex.zl.push_back((xl - mu) / sigma);
            ex.zh.push_back((xh - mu) / sigma);
            ex.E.push_back(std::move(E));
        }
        return ex;
    }

    Eigen::MatrixXf PROsyst::spline2cov(int spline, const PROconfig &config, const PROpeller &prop, const PROmodel &model, const Eigen::VectorXf &params, uint32_t seed) const {
        Eigen::MatrixXf cv = FillSpectra(config, prop, *this, model, params , true, other_index).Spec();

        // Closed form (shiftExpansion): the fractional covariance is exactly F = E[u u^T] with
        // x ~ N(centre, prior), i.e. each knot interval adds E_i M_i E_i^T, M_i the 4x4 matrix of
        // Gaussian moments of z^0..z^6 over the interval. No throws, no noise.
        const std::optional<ShiftExpansion> ex = shiftExpansion(spline, config, prop, model, params);
        if(ex) {
            const size_t nb = config.m_num_variable_bins_total[other_index];
            Eigen::MatrixXd F;
            if(ex->point) {
                F = ex->u0 * ex->u0.transpose();
            } else {
                F = Eigen::MatrixXd::Zero(nb, nb);
                for(size_t i = 0; i < ex->E.size(); ++i) {
                    const std::array<double, 7> J = GaussianMoments(ex->zl[i], ex->zh[i]);
                    Eigen::Matrix4d M;
                    for(int q = 0; q < 4; ++q) for(int r = 0; r < 4; ++r) M(q, r) = J[q + r];
                    F.noalias() += (ex->E[i] * M) * ex->E[i].transpose();
                }
            }
            Eigen::MatrixXf frac_covar_matrix = F.cast<float>();
            // Bins with no CV prediction are zero, like the throw estimate's 0/0 there.
            for(size_t k = 0; k < nb; ++k) {
                if(cv(k, 0) != 0.0f) continue;
                frac_covar_matrix.row(k).setZero();
                frac_covar_matrix.col(k).setZero();
            }
            PROsyst::toFiniteMatrix(frac_covar_matrix);
            return frac_covar_matrix;
        }

        // Distinct seed per throw: FillSplineRandomThrow now uses its seed
        // argument on every call (it used to hold a function-local static RNG
        // that ignored the seed after the first-ever call).
        // Throw i always uses seed+i and lands in specs[i], and the sum below runs
        // in index order, so the result does not depend on the thread count.
        std::vector<Eigen::VectorXf> specs(spline2cov_throws);
        parallel_for(specs.size(), spline2cov_nthreads, [&](size_t i) {
            specs[i] = FillSplineRandomThrow(config, prop, *this, model, params, spline, seed + (uint32_t)i, other_index).Spec();
        });

        int nbins = config.m_num_variable_bins_total[other_index];
        // Covariance over throws as one rank-k update D D^T.
        Eigen::MatrixXf D(nbins, (Eigen::Index)specs.size());
        for(size_t k = 0; k < specs.size(); ++k) D.col(k) = cv.col(0) - specs[k];
        Eigen::MatrixXf mat = Eigen::MatrixXf::Zero(nbins, nbins);
        mat.selfadjointView<Eigen::Lower>().rankUpdate(D);
        { Eigen::MatrixXf sym = mat.selfadjointView<Eigen::Lower>(); mat.swap(sym); }
        mat /= specs.size();

        // Diagonal scaling (O(N^2)); non-finite entries from cv == 0 are zeroed below.
        const Eigen::VectorXf cv_inv = cv.col(0).cwiseInverse();
        Eigen::MatrixXf frac_covar_matrix = cv_inv.asDiagonal() * mat * cv_inv.asDiagonal();
        PROsyst::toFiniteMatrix(frac_covar_matrix);

        return frac_covar_matrix;
    }

    namespace {
        /// Adaptive 7/15-point Gauss-Kronrod quadrature of a vector-valued integrand on [a, b]:
        /// a panel is accepted when its error estimate is below tol_per_unit * its width (so the
        /// target never drops under rounding noise), else bisected, at most depth times.
        template<class Fn>
        Eigen::ArrayXd integrateGK(const Fn &f, double a, double b, double tol_per_unit, int depth) {
            static const double xk[8] = {0.991455371120812639, 0.949107912342758525, 0.864864423359769073, 0.741531185599394440,
                                         0.586087235467691130, 0.405845151377397167, 0.207784955007898468, 0.0};
            static const double wk[8] = {0.022935322010529225, 0.063092092629978553, 0.104790010322250184, 0.140653259715525919,
                                         0.169004726639267903, 0.190350578064785410, 0.204432940075298892, 0.209482141084727828};
            static const double wg[4] = {0.129484966168869693, 0.279705391489276668, 0.381830050505118945, 0.417959183673469388};
            const double c = 0.5 * (a + b), h = 0.5 * (b - a);
            const Eigen::ArrayXd f0 = f(c);
            Eigen::ArrayXd K = wk[7] * f0, Gs = wg[3] * f0;
            for(int i = 0; i < 7; ++i) {
                const Eigen::ArrayXd fp = f(c + h * xk[i]), fm = f(c - h * xk[i]);
                K += wk[i] * (fp + fm);
                if(i % 2 == 1) Gs += wg[i / 2] * (fp + fm);
            }
            K *= h;
            Gs *= h;
            const double err = (K - Gs).abs().maxCoeff();
            if(depth <= 0 || err <= tol_per_unit * (b - a)) return K;
            return integrateGK(f, a, c, tol_per_unit, depth - 1) + integrateGK(f, c, b, tol_per_unit, depth - 1);
        }

        /**
         * Cov(u_a(z1), u_b(z2)) for (z1, z2) standard bivariate normal with correlation rho, u_a,
         * u_b piecewise cubic (PROsyst::ShiftExpansion). Each pair of knot intervals contributes
         * E_a,i N_ij E_b,j^T with N_ij(p, q) = E[z1^p z2^q 1{z1 in I_i, z2 in I_j}]: given z1, z2 is
         * N(rho z1, 1 - rho^2), so the z2 moments are closed form and z1 is integrated numerically.
         */
        Eigen::MatrixXd crossCovariance(const PROsyst::ShiftExpansion &A, const PROsyst::ShiftExpansion &B, double rho) {
            const Eigen::Index nb = A.E.front().rows();
            const size_t na = A.E.size(), nbi = B.E.size();
            const double s = std::sqrt(1.0 - rho * rho);
            const double binom[4][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}, {1, 2, 1, 0}, {1, 3, 3, 1}};
            const double inv_sqrt_2pi = 0.39894228040143267794;
            const double zcut = 12.0;   // Gaussian mass beyond is < 1e-32

            Eigen::MatrixXd EB(4 * nbi, nb);   // stacked E_b,j^T
            for(size_t j = 0; j < nbi; ++j) EB.middleRows(4 * j, 4) = B.E[j].transpose();

            // Integrand over z1: row p, column 4j+q of N_i, flattened column-major (4 x 4*nbi).
            const auto integrand = [&](double z1) {
                Eigen::ArrayXd out(16 * nbi);
                const double phi = inv_sqrt_2pi * std::exp(-0.5 * z1 * z1);
                const double m = rho * z1;
                double zp[4] = {1.0, z1, z1 * z1, z1 * z1 * z1};
                double mp[4] = {1.0, m, m * m, m * m * m};
                double sp[4] = {1.0, s, s * s, s * s * s};
                for(size_t j = 0; j < nbi; ++j) {
                    const std::array<double, 7> J = GaussianMoments((B.zl[j] - m) / s, (B.zh[j] - m) / s);
                    for(int q = 0; q < 4; ++q) {
                        double inner = 0.0;   // E[z2^q 1{z2 in I_j} | z1]
                        for(int k = 0; k <= q; ++k) inner += binom[q][k] * mp[q - k] * sp[k] * J[k];
                        for(int p = 0; p < 4; ++p) out(p + 4 * (4 * j + q)) = phi * zp[p] * inner;
                    }
                }
                return out;
            };

            Eigen::MatrixXd C = Eigen::MatrixXd::Zero(nb, nb);
            for(size_t i = 0; i < na; ++i) {
                const double lo = std::max(A.zl[i], -zcut), hi = std::min(A.zh[i], zcut);
                if(!(lo < hi)) continue;
                const Eigen::ArrayXd flat = integrateGK(integrand, lo, hi, 1e-12, 24);
                const Eigen::Map<const Eigen::MatrixXd> N(flat.data(), 4, 4 * nbi);
                C.noalias() += A.E[i] * (N * EB);
            }
            // Subtract the product of the means: E[u] = sum_i E_i E[z^p 1{z in I_i}].
            auto mean = [](const PROsyst::ShiftExpansion &X) {
                Eigen::VectorXd m = Eigen::VectorXd::Zero(X.E.front().rows());
                for(size_t i = 0; i < X.E.size(); ++i) {
                    const std::array<double, 7> J = GaussianMoments(X.zl[i], X.zh[i]);
                    m += X.E[i] * Eigen::Vector4d(J[0], J[1], J[2], J[3]);
                }
                return m;
            };
            C -= mean(A) * mean(B).transpose();
            return C;
        }
    }

    Eigen::MatrixXf PROsyst::PriorCorrelationCrossTerms(const PROconfig &config, const PROpeller &prop, const PROmodel &model, const Eigen::VectorXf &params, uint32_t seed) const {
        bool correlated = false;
        const Eigen::MatrixXf S = SplinePriorCovariance(config, *this, correlated);
        if(!correlated) return Eigen::MatrixXf();
        const size_t n = GetNSplines();
        const auto gaussian = [&](size_t i) { return !(i < spline_prior_types.size() && spline_prior_types[i] == SplinePriorType::Uniform); };
        std::vector<std::pair<size_t, size_t>> pairs;
        for(size_t i = 0; i < n; ++i)
            for(size_t j = i + 1; j < n; ++j)
                if(gaussian(i) && gaussian(j) && S(i, j) != 0.0f) pairs.emplace_back(i, j);
        if(pairs.empty()) return Eigen::MatrixXf();

        const size_t nb = config.m_num_variable_bins_total[other_index];
        const Eigen::VectorXf cv = FillSpectra(config, prop, *this, model, params, true, other_index).Spec();
        std::map<size_t, std::optional<ShiftExpansion>> expansions;
        auto expansion = [&](size_t i) -> const std::optional<ShiftExpansion> & {
            auto it = expansions.find(i);
            if(it == expansions.end()) it = expansions.emplace(i, shiftExpansion((int)i, config, prop, model, params)).first;
            return it->second;
        };
        // u = 1 - spec/cv of one spline set to x, the others at params (spline2cov's throw path).
        auto shift = [&](size_t i, float x) {
            Eigen::VectorXf p = params;
            p(model.nparams + i) = x;
            const Eigen::VectorXf sp = FillSpectra(config, prop, *this, model, p, true, other_index).Spec();
            Eigen::VectorXd u = Eigen::VectorXd::Zero(nb);
            for(size_t k = 0; k < nb; ++k) if(cv(k) != 0.0f) u(k) = 1.0 - (double)sp(k) / cv(k);
            return u;
        };

        Eigen::MatrixXd X = Eigen::MatrixXd::Zero(nb, nb);
        size_t n_exact = 0, n_thrown = 0;
        for(const auto &[i, j] : pairs) {
            const double si = S(i, i), sj = S(j, j);
            if(!(si > 0.0 && sj > 0.0)) continue;
            const double rho = std::clamp((double)S(i, j) / std::sqrt(si * sj), -1.0, 1.0);
            const std::optional<ShiftExpansion> &ei = expansion(i), &ej = expansion(j);
            Eigen::MatrixXd C;
            if(ei && ej) {
                if(ei->point || ej->point) continue;   // a zero-width prior has no covariance
                C = crossCovariance(*ei, *ej, rho);
                ++n_exact;
            } else {
                // No closed form for one of the two: paired throws of the bivariate prior.
                std::mt19937 rng(seed + (uint32_t)(i * 7919u + j));
                std::normal_distribution<double> d;
                const double c = std::sqrt(1.0 - rho * rho);
                const float mi = spline_centers(i), mj = spline_centers(j);
                const float wi = std::abs(spline_priors(i)), wj = std::abs(spline_priors(j));
                Eigen::VectorXd sa = Eigen::VectorXd::Zero(nb), sb = Eigen::VectorXd::Zero(nb);
                Eigen::MatrixXd sab = Eigen::MatrixXd::Zero(nb, nb);
                const size_t T = std::max<size_t>(spline2cov_throws, 2);
                for(size_t t = 0; t < T; ++t) {
                    const double z1 = d(rng), z2 = rho * z1 + c * d(rng);
                    const Eigen::VectorXd ua = shift(i, mi + wi * (float)z1), ub = shift(j, mj + wj * (float)z2);
                    sa += ua;
                    sb += ub;
                    sab.noalias() += ua * ub.transpose();
                }
                C = sab / (double)T - (sa / (double)T) * (sb / (double)T).transpose();
                ++n_thrown;
            }
            X += C + C.transpose();
        }
        Eigen::MatrixXf out = X.cast<float>();
        for(size_t k = 0; k < nb; ++k) {
            if(cv(k) != 0.0f) continue;
            out.row(k).setZero();
            out.col(k).setZero();
        }
        PROsyst::toFiniteMatrix(out);
        log<LOG_INFO>(L"%1% || Prior-correlation cross terms for %2% correlated spline pair(s) (%3% closed form, %4% from %5% paired throws).")
            % __func__ % pairs.size() % n_exact % n_thrown % spline2cov_throws;
        return out;
    }

    void PROsyst::PropagateDerivedNames(const PROconfig& config, const std::string& parent, size_t n_spl_before, size_t n_cov_before) {
        // The maps are populated by the XML parser for the parent only; append entries for the
        // dynamically generated names so tag grouping, plot labels and name lookups all resolve.
        PROconfig& mut_config = const_cast<PROconfig&>(config);
        auto parent_tags_it = mut_config.m_mcgen_variation_tags.find(parent);
        auto parent_plotname_it = mut_config.m_mcgen_variation_plotname_map.find(parent);
        std::vector<std::string> &children = mut_config.m_mcgen_variation_children[parent];
        auto propagate = [&](const std::string& child_name) {
            if(parent_tags_it != mut_config.m_mcgen_variation_tags.end())
                mut_config.m_mcgen_variation_tags[child_name] = parent_tags_it->second;
            if(parent_plotname_it != mut_config.m_mcgen_variation_plotname_map.end()) {
                // Append the "_decomp_knob_<i>" / "_resid_cov" suffix onto the parent plotname.
                const std::string suffix = child_name.substr(parent.size());
                mut_config.m_mcgen_variation_plotname_map[child_name] = parent_plotname_it->second + suffix;
            }
            if(std::find(children.begin(), children.end(), child_name) == children.end()) children.push_back(child_name);
        };
        for(size_t si = n_spl_before; si < spline_names.size(); ++si) propagate(spline_names[si]);
        for(size_t ci = n_cov_before; ci < covar_names.size(); ++ci) propagate(covar_names[ci]);
    }

    Eigen::MatrixXf PROsyst::SumMatrices() const{

        Eigen::MatrixXf sum_matrix;


        if(covmat.size()){
            int nbins = (covmat.begin())->rows();

            sum_matrix = Eigen::MatrixXf::Zero(nbins, nbins);

            for(auto& p : covmat){
                sum_matrix += p;
            }

        }else{
            log<LOG_ERROR>(L"%1% || There is no covariance available!") % __func__;
            log<LOG_ERROR>(L"%1% || Returning empty matrix") % __func__;

        }
        return sum_matrix;
    }

    Eigen::MatrixXf PROsyst::SumMatrices(const std::vector<std::string>& sysnames) const{

        Eigen::MatrixXf sum_matrix;
        if(covmat.size()){
            int nbins = (covmat.begin())->rows();

            sum_matrix = Eigen::MatrixXf::Zero(nbins, nbins);
        }
        else{
            log<LOG_ERROR>(L"%1% || There is no covariance available!!") % __func__;
            log<LOG_ERROR>(L"%1% || Returning empty matrix") % __func__;
            return sum_matrix;
        }


        for(auto& sys : sysnames){
            if(syst_map.find(sys) == syst_map.end() || syst_map.at(sys).second != SystType::Covariance){
                log<LOG_INFO>(L"%1% || No matrix in the map matches with name %2%, Skip") % __func__ % sys.c_str();
            }else{
                sum_matrix += covmat.at(syst_map.at(sys).first);
            }
        }

        return sum_matrix;
    }

    void PROsyst::CreateMatrix(const SystStruct& syst){
        //generate matrix only if it's not already in the map
        if(syst_map.find(syst.GetSysName()) == syst_map.end())
            RegisterMatrix(syst, PROsyst::GenerateCovarMatrices(syst));
    }

    void PROsyst::RegisterMatrix(const SystStruct& syst, std::pair<Eigen::MatrixXf, Eigen::MatrixXf> &&matrices){
        std::string sysname = syst.GetSysName();
        if(syst_map.find(sysname) != syst_map.end()) return;

        // If inflate is set, scale the covariance by inflate^2 (uncertainty scales by inflate).
        // The correlation matrix is unchanged by a constant scaling.
        if(syst.inflate != 1.0f) {
            log<LOG_INFO>(L"%1% || Applying inflate=%2% (covariance x %3%) for systematic %4%") % __func__ % syst.inflate % (syst.inflate * syst.inflate) % sysname.c_str();
            matrices.first *= syst.inflate * syst.inflate;
        }

        syst_map[sysname] = {covmat.size(), SystType::Covariance};
        covmat.push_back(std::move(matrices.first));
        corrmat.push_back(std::move(matrices.second));
    }

    void PROsyst::CreateFlatMatrix(const PROconfig &config, const SystStruct& syst){
        std::string sysname = syst.GetSysName();
        log<LOG_INFO>(L"%1% || Generating a FLAT norm covariance matrix.") % __func__ ;
        int nbins = config.m_num_variable_bins_total[other_index];
        Eigen::MatrixXf fracM = Eigen::MatrixXf::Zero(nbins, nbins);
        Eigen::MatrixXf corrM = Eigen::MatrixXf::Identity(nbins, nbins);

        // Split on the LAST colon: the percent never contains one, and the
        // pattern may (regex constructs like (?:...) or [[:alpha:]]).
        size_t colonPos = sysname.rfind(':');
        if (colonPos == std::string::npos) {
            log<LOG_ERROR>(L"%1% || ERROR, you asked for a flat systematic but its not in NAME:percentate format %2%") % __func__  % sysname.c_str();
            exit(EXIT_FAILURE);
        }

        std::string wild = sysname.substr(0, colonPos);
        std::string sflat_percent  = sysname.substr(colonPos + 1);
        float flat_percent = std::stof(sflat_percent);


        log<LOG_INFO>(L"%1% || Wildcard %2% (and percent %3%) which matches: ") % __func__  % wild.c_str() % flat_percent;
        // Unanchored regex (plain substrings behave as before); see PROconfig.h.
        std::vector<std::string> flatnames = MatchNames(config.m_fullnames, wild, "flat systematic '" + sysname + "'");
        if(flatnames.empty()) {
            log<LOG_ERROR>(L"%1% || ERROR: flat systematic '%2%' pattern '%3%' matches NO subchannel fullname. Fullnames are <mode>_<detector>_<channel>_<subchannel>; matching is an unanchored regex (plain substrings work).") % __func__ % sysname.c_str() % wild.c_str();
            exit(EXIT_FAILURE);
        }
        log<LOG_INFO>(L"%1% || %2% . ") % __func__  % flatnames;

        std::vector<size_t> flatbins;
        for(auto &name: flatnames){
            size_t is = config.GetSubchannelIndex(name);     
            size_t ic = config.GetLocalChannelIndexFromGlobalSubchannelIndex(is);     


            size_t start = config.GetGlobalVariableBinStart(is, other_index);
            for(size_t b = 0; b < config.m_channel_variable_bins[ic][other_index].NBins(); b++) {
                fracM(start+b,start+b)=flat_percent*flat_percent;
                flatbins.push_back(start+b);
            }
        }
        log<LOG_INFO>(L"%1% || and fills bins  %2%  .") % __func__  %  flatbins;

        syst_map[sysname] = {covmat.size(), SystType::Covariance};

        covmat.push_back(fracM);
        corrmat.push_back(corrM);

        return;
    }

    void PROsyst::CreateNormMatrix(const PROconfig &config, const SystStruct& syst){
        std::string sysname = syst.GetSysName();
        log<LOG_INFO>(L"%1% || Generating a correlated normalization covariance matrix for %2%.") % __func__ % sysname.c_str();

        int nbins = config.m_num_variable_bins_total[other_index];
        Eigen::MatrixXf fracM = Eigen::MatrixXf::Zero(nbins, nbins);
        Eigen::MatrixXf corrM = Eigen::MatrixXf::Zero(nbins, nbins);
        const float covariance = syst.norm_value * syst.norm_value * syst.inflate * syst.inflate;

        for(int row : syst.norm_bins){
            for(int col : syst.norm_bins){
                fracM(row, col) = covariance;
                corrM(row, col) = 1.0;
            }
        }

        syst_map[sysname] = {covmat.size(), SystType::Covariance};
        covmat.push_back(fracM);
        corrmat.push_back(corrM);
    }

    Eigen::MatrixXf PROsyst::LoadExternalFractionalCovariance(const PROconfig &config, const SystStruct& syst){
        //this is matrix name
        std::string matrixname = syst.GetSysName();
        std::string filename = syst.external_filename;
        log<LOG_INFO>(L"%1% || Loading a TMatrix from %2% named %3%") % __func__ % filename.c_str() % matrixname.c_str();
        // The external matrix is generated in the systematic's own binning, so size against syst.binning.
        // (For the "external_covariance" mode this is gated to equal other_index by the caller.)
        int nbins = config.m_num_variable_bins_total[syst.binning];
        Eigen::MatrixXf fracM = Eigen::MatrixXf::Zero(nbins, nbins);

        TFile* file = TFile::Open(filename.c_str(), "READ");
        if(!file || file->IsZombie()){
            log<LOG_ERROR>(L"%1% || Failed to open file: %2%") % __func__ % filename.c_str();
            exit(EXIT_FAILURE);
        }

        TMatrixD* tmatrix = dynamic_cast<TMatrixD*>(file->Get(matrixname.c_str()));
        if(!tmatrix){
            log<LOG_ERROR>(L"%1% || Failed to load TMatrixD named %2% from file %3%") % __func__ % matrixname.c_str() % filename.c_str();
            file->Close();
            delete file;
            exit(EXIT_FAILURE);
        }

        // Check dimensions match expected size
        int nrows = tmatrix->GetNrows();
        int ncols = tmatrix->GetNcols();
        if(nrows != nbins || ncols != nbins){
            log<LOG_ERROR>(L"%1% || Dimension mismatch: TMatrixD is %2%x%3% but expected %4%x%4%") 
                % __func__ % nrows % ncols % nbins;
            file->Close();
            delete file;
            exit(EXIT_FAILURE);
        }

        // Copy TMatrixD values into Eigen matrix
        for(int i = 0; i < nbins; ++i){
            for(int j = 0; j < nbins; ++j){
                fracM(i, j) = static_cast<float>((*tmatrix)(i, j));
            }
        }

        // Clean up ROOT objects
        file->Close();
        delete file;

        // Zero out any NaN or infinite values
        PROsyst::toFiniteMatrix(fracM);

        // Check if matrix is positive semi-definite
        if(!PROsyst::isPositiveSemiDefinite_WithTolerance(fracM, 2.0*Eigen::NumTraits<float>::dummy_precision())){
            log<LOG_WARNING>(L"%1% || External covariance matrix %2% is not positive semi-definite!")
                % __func__ % matrixname.c_str();
        }

        log<LOG_INFO>(L"%1% || Successfully loaded %2%x%3% covariance matrix %4%")
            % __func__ % nbins % nbins % matrixname.c_str();

        return fracM;
    }

    void PROsyst::LoadExternalCovarianceMatrix(const PROconfig &config, const SystStruct& syst){
        RegisterExternalCovariance(syst, LoadExternalFractionalCovariance(config, syst));
    }

    void PROsyst::RegisterExternalCovariance(const SystStruct& syst, Eigen::MatrixXf fracM){
        std::string matrixname = syst.GetSysName();

        // If inflate is set, scale the covariance by inflate^2 (uncertainty scales by inflate).
        if(syst.inflate != 1.0f) {
            log<LOG_INFO>(L"%1% || Applying inflate=%2% (covariance x %3%) for systematic %4%") % __func__ % syst.inflate % (syst.inflate * syst.inflate) % matrixname.c_str();
            fracM *= syst.inflate * syst.inflate;
        }

        // Generate correlation matrix from fractional covariance
        Eigen::MatrixXf corrM = PROsyst::GenerateCorrMatrix(fracM);

        syst_map[matrixname] = {covmat.size(), SystType::Covariance};
        covmat.push_back(fracM);
        corrmat.push_back(corrM);

        return;
    }

    std::pair<Eigen::MatrixXf, Eigen::MatrixXf>  PROsyst::GenerateCovarMatrices(const SystStruct& sys_obj, const std::vector<std::pair<size_t,size_t>> *shape_blocks){
        //get fractional covar
        Eigen::MatrixXf frac_covar_matrix = PROsyst::GenerateFracCovarMatrix(sys_obj, shape_blocks);

        //get fractional covariance matrix
        Eigen::MatrixXf corr_covar_matrix = PROsyst::GenerateCorrMatrix(frac_covar_matrix);

        return std::pair<Eigen::MatrixXf, Eigen::MatrixXf>({frac_covar_matrix, corr_covar_matrix});
    }

    Eigen::MatrixXf PROsyst::GenerateFullCovarMatrix(const SystStruct& sys_obj, const std::vector<std::pair<size_t,size_t>> *shape_blocks){
        int n_universe = sys_obj.GetNUniverse(); 
        std::string sys_name = sys_obj.GetSysName();

        const PROspec& cv_spec = sys_obj.CV();
        int nbins = cv_spec.GetNbins();

        //build full covariance matrix 
        // Covariance over universes as one rank-k update D D^T / n_universe.
        Eigen::MatrixXf D(nbins, n_universe);
        for(int i = 0; i != n_universe; ++i){
            if(shape_blocks){
                // Shape-only: rescale the universe to the CV integral PER CHANNEL, the same
                // domain the metric's per-channel prediction/data rescale uses. (A global
                // integral would leave channel-to-channel normalisation modes in the matrix
                // that the residual can never see.)
                Eigen::VectorXf var = sys_obj.Variation(i).Spec();
                ShapeRescaleUniverse(*shape_blocks, cv_spec.Spec(), var);
                D.col(i) = cv_spec.Spec() - var;
            }else{
                D.col(i) = (cv_spec - sys_obj.Variation(i)).Spec();
            }
        }
        Eigen::MatrixXf full_covar_matrix = Eigen::MatrixXf::Zero(nbins, nbins);
        if(n_universe > 0) {
            full_covar_matrix.selfadjointView<Eigen::Lower>().rankUpdate(D, 1.0f / static_cast<float>(n_universe));
            Eigen::MatrixXf sym = full_covar_matrix.selfadjointView<Eigen::Lower>();
            full_covar_matrix.swap(sym);
        }

        return full_covar_matrix;
    }

    Eigen::MatrixXf PROsyst::GenerateFracCovarMatrix(const SystStruct& sys_obj, const std::vector<std::pair<size_t,size_t>> *shape_blocks){

        //build full covariance matrix 
        Eigen::MatrixXf full_covar_matrix = PROsyst::GenerateFullCovarMatrix(sys_obj, shape_blocks);

        //build fractional covariance matrix 
        //first, get the matrix with diagonal being reciprocal of CV spectrum prdiction
        const PROspec& cv_spec = sys_obj.CV();
        int nbins = cv_spec.GetNbins();
        // Diagonal scaling (O(N^2)) instead of dense diagonal products.
        Eigen::VectorXf cv_inv(nbins);
        for(int i =0; i != nbins; ++i)
            cv_inv(i) = 1.0/cv_spec.GetBinContent(i);

        //second, get fractioal covar
        Eigen::MatrixXf frac_covar_matrix = cv_inv.asDiagonal() * full_covar_matrix * cv_inv.asDiagonal();

        //zero out nans 
        PROsyst::toFiniteMatrix(frac_covar_matrix);

        //check if it's good
        if(!PROsyst::isPositiveSemiDefinite_WithTolerance(frac_covar_matrix,10.0*Eigen::NumTraits<float>::dummy_precision())){
            log<LOG_ERROR>(L"%1% || Fractional Covariance Matrix is not positive semi-definite!") % __func__;
            log<LOG_ERROR>(L"Terminating.");
            log<LOG_ERROR>(L" Matrix is %1% .") % frac_covar_matrix;
            exit(EXIT_FAILURE);
        }

        return frac_covar_matrix;
    }

    Eigen::MatrixXf PROsyst::GenerateCorrMatrix(const Eigen::MatrixXf& frac_matrix){
        int nbins = frac_matrix.rows();
        Eigen::MatrixXf corr_covar_matrix = frac_matrix;

        // Diagonal scaling (O(N^2)) instead of dense diagonal products.
        Eigen::VectorXf error_reciprocal(nbins);
        for(int i = 0; i != nbins; ++i){
            if(frac_matrix(i,i) != 0){
                float temp = sqrt(frac_matrix(i,i));
                error_reciprocal(i) = 1.0/temp;
            }
            else
                error_reciprocal(i) = 1.0;
        }


        corr_covar_matrix = error_reciprocal.asDiagonal() * corr_covar_matrix * error_reciprocal.asDiagonal();

        //zero out nans 
        PROsyst::toFiniteMatrix(corr_covar_matrix);
        return corr_covar_matrix;
    }


    void PROsyst::toFiniteMatrix(Eigen::MatrixXf& in_matrix){
        if(!PROsyst::isFiniteMatrix(in_matrix)){
            log<LOG_DEBUG>(L"%1% || Changing Nan/inf values to 0.0") % __func__;
            in_matrix = in_matrix.unaryExpr([](float v) -> float { return std::isfinite(v) ? v : 0.0f; });

        }
        return;
    }

    bool PROsyst::isFiniteMatrix(const Eigen::MatrixXf& in_matrix){

        //check for nan and infinite
        if(!in_matrix.allFinite()){
            log<LOG_DEBUG>(L"%1% || Matrix has Nan or non-finite values.") % __func__ ;
            return false;
        }
        return true;
    }

    bool PROsyst::isPositiveSemiDefinite(const Eigen::MatrixXf& in_matrix){

        //first, check if it's symmetric 
        if(!in_matrix.isApprox(in_matrix.transpose(), 10.0f*Eigen::NumTraits<float>::dummy_precision())){
            log<LOG_ERROR>(L"%1% || Covariance matrix is not symmetric, with tolerance of %2%") % __func__ % float(10.0f*Eigen::NumTraits<float>::dummy_precision());
            return false;
        }

        //second, check if it's positive semi-definite;
        Eigen::LDLT<Eigen::MatrixXf> llt(in_matrix);
        if((llt.info() == Eigen::NumericalIssue ) || (!llt.isPositive()) )
            return false;

        return true;

    }

    bool PROsyst::isPositiveSemiDefinite_WithTolerance(const Eigen::MatrixXf& in_matrix, float tolerance ){

        //first, check if it's symmetric 
        if(!in_matrix.isApprox(in_matrix.transpose(), Eigen::NumTraits<float>::dummy_precision())){
            log<LOG_ERROR>(L"%1% || Covariance matrix is not symmetric, with tolerance of %2%") % __func__ % Eigen::NumTraits<float>::dummy_precision();
            return false;
        }


        //second, check if it's positive semi-definite;
        // Fast path: Cholesky of M + tol*I succeeds iff all eigenvalues > -tol; eigensolver only on failure.
        {
            Eigen::MatrixXd shifted = in_matrix.cast<double>();
            shifted.diagonal().array() += (double)tolerance;
            Eigen::LLT<Eigen::MatrixXd> llt(shifted);
            if(llt.info() == Eigen::Success) return true;
            log<LOG_DEBUG>(L"%1% || Cholesky fast path failed; checking eigenvalues explicitly") % __func__;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> eigensolver(in_matrix);
        if(eigensolver.info() != Eigen::Success){
            log<LOG_ERROR>(L"%1% || Failing to get eigenvalues..") % __func__ ;
            return false;
        }

        Eigen::VectorXf eigenvals = eigensolver.eigenvalues();
        for(auto val : eigenvals ){
            if(val < 0 && fabs(val) > tolerance){
                log<LOG_ERROR>(L"%1% || Matrix is not PSD. Found negative eigenvalues beyond tolerance (%2%): %3%") % __func__ % tolerance % val;
                return false;
            }
        }
        return true;

    }


    float PROsyst::GetSplineShift(int spline_num, float shift, int bin) const {
        const Spline& spline = splines[spline_num];
        if (bin < 0 || bin >= spline.bins) return -1;

        // Find the right segment; segments are sorted by knob value.
        int offset = bin * spline.segments_per_bin;
        const SplineSegment* segs = &spline.segments[offset];
        const SplineSegment* end = segs + spline.segments_per_bin;
        const SplineSegment* seg = std::upper_bound(segs, end, shift, [](float x, const SplineSegment& s) { return x < s.knot; });
        if (seg != segs) --seg; // seg is now the last k_i such that k_i < shift

        float hi = seg + 1 < end ? seg[1].knot : spline.knot_hi;
        float x = (shift - seg->knot) / (hi - seg->knot); // normalize to [0, 1]
        const auto& c = seg->coeffs;
        return c[0] + x*(c[1] + x*(c[2] + x*c[3]));
    }

    float PROsyst::GetSplineShiftDeriv(int spline_num, float shift, int bin) const {
        const Spline& spline = splines[spline_num];
        if (bin < 0 || bin >= spline.bins) return 0;

        // Same segment lookup as GetSplineShift so value and derivative always
        // come from the same cubic.
        int offset = bin * spline.segments_per_bin;
        const SplineSegment* segs = &spline.segments[offset];
        const SplineSegment* end = segs + spline.segments_per_bin;
        const SplineSegment* seg = std::upper_bound(segs, end, shift, [](float x, const SplineSegment& s) { return x < s.knot; });
        if (seg != segs) --seg;

        float hi = seg + 1 < end ? seg[1].knot : spline.knot_hi;
        float width = hi - seg->knot;
        float x = (shift - seg->knot) / width;
        const auto& c = seg->coeffs;
        // d/dshift of c0 + x(c1 + x(c2 + x c3)) with x = (shift-knot)/width
        return (c[1] + x*(2.0f*c[2] + 3.0f*x*c[3])) / width;
    }

    int PROsyst::FactorColumn(int i) const {
        // g gets the group the spline belongs to, g = -1 if the spline does not belong to any
        // group or the argument i is out of bounds of the quadratic_group_of vector
        const int g = (i >= 0 && i < (int)quadratic_group_of.size()) ? quadratic_group_of[i] : -1;
        return g < 0 ? i : quadratic_groups[g].members.front();
    }

    float PROsyst::GetSplineFactor(int i, const Eigen::VectorXf& shifts, int bin) const {
        const int g = (i >= 0 && i < (int)quadratic_group_of.size()) ? quadratic_group_of[i] : -1;
        if(g < 0) return GetSplineShift(i, shifts(i), bin); // spline does not belong to any group, return usual shift
        const QuadraticSplineGroup& grp = quadratic_groups[g];
        if(i != grp.members.front()) return 1.0f;   // the first member carries the whole group
        if(bin < 0 || bin >= grp.cross.rows()) return 1.0f;  // out of bounds
        const int n = (int)grp.members.size();
        float r = 1.0f;
        int p = 0;

        // Get additive response for quadratic spline group
        for(int a = 0; a < n; ++a) {
            const int ma = grp.members[a];
            r += GetSplineShift(ma, shifts(ma), bin) - 1.0f; // Get linear terms
            for(int b = a + 1; b < n; ++b, ++p) {
                r += grp.cross(bin, p) * shifts(ma) * shifts(grp.members[b]); // Get quadratic terms
            }
        }
        return r;
    }

    float PROsyst::GetSplineFactorDeriv(int i, const Eigen::VectorXf& shifts, int bin) const {
        const int g = (i >= 0 && i < (int)quadratic_group_of.size()) ? quadratic_group_of[i] : -1;
        if(g < 0) return GetSplineShiftDeriv(i, shifts(i), bin); // spline does not belong to any group, return usual deriv
        const QuadraticSplineGroup& grp = quadratic_groups[g];
        if(bin < 0 || bin >= grp.cross.rows()) return 0.0f; // out of bounds
        float d = GetSplineShiftDeriv(i, shifts(i), bin); // derivative from linear term
        const int n = (int)grp.members.size();
        int p = 0;
        for(int a = 0; a < n; ++a)
            for(int b = a + 1; b < n; ++b, ++p) {
                if(grp.members[a] == i)      d += grp.cross(bin, p) * shifts(grp.members[b]);
                else if(grp.members[b] == i) d += grp.cross(bin, p) * shifts(grp.members[a]);
            }
        return d;
    }

    void PROsyst::FillSplineCrossQuad(const SystStruct& syst, const PROconfig& config) {
        // Shape-only rescales every member knob spectrum to the CV integral per channel before the
        // ratio; a per-channel normalised response is a ratio of quadratics, not a quadratic, so the
        // additive group form is not exact there and the raw CROSS universes would not match the
        // rescaled member splines anyway.
        if(shape_only) {
            log<LOG_ERROR>(L"%1% || spline_cross_quad '%2%' is not supported with --shape-only: the additive cross-term response assumes an unnormalised, degree-2 response.") % __func__ % syst.systname.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        const std::vector<std::string>& names = config.m_mcgen_variation_cross_quad_splines.at(syst.systname);
        QuadraticSplineGroup grp;
        for(const std::string& name : names) {
            auto it = syst_map.find(name);
            if(it == syst_map.end() || it->second.second != SystType::Spline) {
                log<LOG_ERROR>(L"%1% || spline_cross_quad '%2%': member '%3%' is not a spline in this PROsyst.") % __func__ % syst.systname.c_str() % name.c_str();
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            const int m = (int)it->second.first;
            if(spline_binnings[m] != syst.binning || quadratic_group_of[m] != -1 || config.m_mcgen_variation_inflate.count(name)) {
                log<LOG_ERROR>(L"%1% || spline_cross_quad '%2%': member '%3%' must share its binning, belong to no other group and carry no inflate=.") % __func__ % syst.systname.c_str() % name.c_str();
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            grp.members.push_back(m);
        }
        const int n = (int)grp.members.size();
        const int npairs = n * (n - 1) / 2;
        if((int)syst.p_multi_spec.size() != 1 + npairs) {
            log<LOG_ERROR>(L"%1% || spline_cross_quad '%2%': branch has %3% entries but %4% members need 1 + %5%.") % __func__ % syst.systname.c_str() % syst.p_multi_spec.size() % n % npairs;
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        // Universe u holds the weight at design point u (knob values are 0..npairs, so u == entry).
        // Ratio to entry 0 is the response R(e_i+e_j); subtract what the members' splines already
        // give at +1 to leave the pure cross coefficient e_ij = R - s_i(1) - s_j(1) + 1.
        const int nbins = syst.p_cv->GetNbins();
        const Eigen::VectorXf& u0 = syst.p_multi_spec[0]->Spec();
        grp.cross = Eigen::MatrixXf::Zero(nbins, npairs);
        int p = 0;
        for(int a = 0; a < n; ++a) {
            for(int b = a + 1; b < n; ++b, ++p) {
                const Eigen::VectorXf& up = syst.p_multi_spec[1 + p]->Spec();
                for(int k = 0; k < nbins; ++k) {
                    if(u0(k) == 0) continue;
                    // Subtract individual responses from joint response
                    grp.cross(k, p) = up(k) / u0(k) - GetSplineShift(grp.members[a], 1.0f, k) - GetSplineShift(grp.members[b], 1.0f, k) + 1.0f;
                }
            }
        }
        // Even knot spacing is required here, though not for ordinary splines. The group's factor
        // 1 + sum(s_i - 1) + sum e_ij eta_i eta_j is exact for a quadratic response only if each
        // member's spline s_i(eta) is itself exactly 1 + b eta + d eta^2 between knots. PROfit's
        // Hermite segments take the slope at a knot as (y2-y0)/2, which is the derivative of a
        // parabola only when the neighbouring knots are equidistant (any spacing, not just unit).
        // With uneven knobvals s_i still passes through every knot, so the e_ij extraction above
        // and the on-axis quadraticity probe below are unaffected and would report a perfect fit,
        // but s_i bows off the parabola BETWEEN knots and the group response silently loses the
        // exactness.
        for(int m : grp.members) {
            std::vector<float> kn;   // this member's knot positions in knob units, e.g. -3,-2,-1,0,1,2,3
            for(int seg = 0; seg < splines[m].segments_per_bin; ++seg) kn.push_back(splines[m].segments[seg].knot);  // each segment starts at a knot
            kn.push_back(splines[m].knot_hi);   // ... and the last segment ends at knot_hi
            for(size_t q = 2; q < kn.size(); ++q) {
                const float d0 = kn[1] - kn[0], dq = kn[q] - kn[q-1];   // first gap is the reference; every later gap must match it
                if(std::abs(dq - d0) > 1e-4f * std::max(std::abs(d0), 1.0f)) {   // relative 1e-4 tolerance, floored at 1 knob unit
                    log<LOG_ERROR>(L"%1% || spline_cross_quad '%2%': member '%3%' has unevenly spaced knobvals (%4% then %5%). PROfit's spline is then not exact for a quadratic between knots, so the group response would be silently wrong. Use evenly spaced knobvals.")
                        % __func__ % syst.systname.c_str() % spline_names[m].c_str() % d0 % dq;
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);
                }
            }
        }

        const Eigen::VectorXf& cv_spec = syst.p_cv->Spec();  // used to skip bins with no MC

        // The additive form 1 + sum(s_i - 1) + ... assumes s_i(0) = 1 for every member
        for(int m : grp.members) {
            for(int k = 0; k < nbins; ++k) {
                if(cv_spec(k) <= 0) continue;
                const float s0 = GetSplineShift(m, 0.0f, k);
                if(std::abs(s0 - 1.0f) > 1e-5f) {
                    log<LOG_ERROR>(L"%1% || spline_cross_quad '%2%': member '%3%' gives s(0) = %4% (not 1) in bin %5%. The additive group response assumes s_i(0) = 1; set force_0_cv=\"true\" on the member.")
                        % __func__ % syst.systname.c_str() % spline_names[m].c_str() % s0 % k;
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);
                }
            }
        }

        // The additive group response is exact only if each member's per-bin response really is
        // quadratic in its parameter. The on-axis knots over-determine that: b and d are fixed by
        // the +-1 knots alone, so every knot beyond them is a prediction. Check it. 
        constexpr float quad_tol = 1e-3f;                    // relative departure above which the group is flagged approximate

        // Track the single worst offender across all members, bins and knots for the log message.
        float worst = 0.0f;
        int worst_m = -1, worst_bin = -1;
        float worst_knob = 0.0f, worst_pred = 0.0f, worst_got = 0.0f;
        for(int m : grp.members) {
            std::vector<float> probes;   // the member's own knots beyond +-1; same in every bin
            for(int seg = 0; seg < splines[m].segments_per_bin; ++seg) {
                if(std::abs(splines[m].segments[seg].knot) > 1.0f) probes.push_back(splines[m].segments[seg].knot);
            }
            if(std::abs(spline_hi[m]) > 1.0f) probes.push_back(spline_hi[m]);   // the last knot is not a segment start
            for(int k = 0; k < nbins; ++k) {
                if(cv_spec(k) <= 0) continue;
                // Fit 1 + b eta + d eta^2 through the +-1 knots alone (s(0) = 1 by construction):
                // the odd part gives the slope b, the even part the curvature d.
                const float sp = GetSplineShift(m, 1.0f, k), sm = GetSplineShift(m, -1.0f, k);
                const float b = 0.5f * (sp - sm), d = 0.5f * (sp + sm) - 1.0f;
                for(float knob : probes) {
                    const float pred = 1.0f + b * knob + d * knob * knob;   // what a quadratic predicts at the outer knot
                    const float got  = GetSplineShift(m, knob, k);         // what the MC universe actually gave there
                    const float rel  = std::abs(got - pred) / std::max(std::abs(got), 1e-3f);   // floor avoids dividing by a ~0 response
                    if(rel > worst) { worst = rel; worst_m = m; worst_bin = k; worst_knob = knob; worst_pred = pred; worst_got = got; }
                }
            }
        }
        if(worst > quad_tol) {
            log<LOG_WARNING>(L"%1% || spline_cross_quad '%2%': member '%3%' is NOT quadratic in its parameter -- at bin %4%, knob %5% the +-1 knots predict %6% but the spline gives %7% (%8% relative). The additive cross-term response is exact only for a degree-2 response, so this group's prediction is approximate.")
                % __func__ % syst.systname.c_str() % spline_names[worst_m].c_str() % worst_bin % worst_knob % worst_pred % worst_got % worst;
        }

        std::string pair_map;
        int q = 0;
        for(int a = 0; a < n; ++a) {
            for(int b2 = a + 1; b2 < n; ++b2, ++q) {
                pair_map += " " + std::to_string(1 + q) + ":(" + spline_names[grp.members[a]] + "," + spline_names[grp.members[b2]] + ")"; 
            }
        }
        for(int m : grp.members) quadratic_group_of[m] = (int)quadratic_groups.size();
        log<LOG_INFO>(L"%1% || spline_cross_quad '%2%': %3% splines coupled through %4% cross terms per bin (%5% bins); worst on-axis departure from a quadratic %6% (tolerance %7%). Branch entry -> pair:%8%")
            % __func__ % syst.systname.c_str() % n % npairs % nbins % worst % quad_tol % pair_map.c_str();
        quadratic_groups.push_back(std::move(grp));
    }

    void PROsyst::CopyQuadraticGroups(PROsyst& ret, const std::vector<int>& new_index) const {
        ret.quadratic_group_of.assign(ret.splines.size(), -1);
        for(const QuadraticSplineGroup& g : quadratic_groups) {
            QuadraticSplineGroup copy = g;
            int kept = 0;
            for(int& m : copy.members) {
                m = (m >= 0 && m < (int)new_index.size()) ? new_index[m] : -1;
                kept += (m >= 0);
            }
            if(kept != (int)copy.members.size()) {
                if(kept > 1)
                    log<LOG_WARNING>(L"%1% || A spline_cross_quad group lost members in this subset; its %2% surviving splines are combined multiplicatively.") % __func__ % kept;
                continue;
            }
            for(int m : copy.members) ret.quadratic_group_of[m] = (int)ret.quadratic_groups.size();
            ret.quadratic_groups.push_back(std::move(copy));
        }
    }

    float PROsyst::SmoothingWidth(const PROconfig &config, const SystStruct &syst) {
        if (syst.mode == "norm" || syst.mode == "explicit_spline") return 0.0f;
        const auto width = config.m_mcgen_variation_smooth.find(syst.systname);
        return width != config.m_mcgen_variation_smooth.end() ? width->second : 0.0f;
    }

    void PROsyst::SmoothSplineRatios(const PROconfig &config, int binning, const PROspec &cv,
                                     std::vector<PROspec> &ratios, float sigma_bins) {
        const Eigen::VectorXf &cv_content = cv.Spec();
        const Eigen::VectorXf &cv_error = cv.Error();
        const Eigen::Index num_bins = cv_content.size();
        if (binning < 0 || binning >= (int)config.m_num_variables || num_bins != (Eigen::Index)config.m_num_variable_bins_total[binning]) {
            log<LOG_WARNING>(L"%1% || Spectrum size %2% does not match binning %3%; skipping smoothing.") % __func__ % num_bins % binning;
            return;
        }

        // Weight of each bin: the CV effective event count (content/error)^2, or the content if
        // the CV has no errors. Empty bins get 0 and are left unsmoothed.
        const bool cv_has_errors = cv_error.size() == num_bins;
        Eigen::VectorXf weight = Eigen::VectorXf::Zero(num_bins);
        for (Eigen::Index bin = 0; bin < num_bins; ++bin) {
            const float content = cv_content(bin);
            if (!(content > 0.0f) || !std::isfinite(content)) continue;
            const float error = cv_has_errors ? cv_error(bin) : 0.0f;
            const bool usable_error = error > 0.0f && std::isfinite(error);
            weight(bin) = usable_error ? (content / error) * (content / error) : content;
        }

        // Skip the knob = 0 ratio (exactly 1) so round-off can't move the spline off 1 there.
        std::vector<size_t> knobs_to_smooth;
        for (size_t knob = 0; knob < ratios.size(); ++knob) {
            const bool exactly_one = (ratios[knob].Spec().array() == 1.0f).all();
            if (!exactly_one) knobs_to_smooth.push_back(knob);
        }
        if (knobs_to_smooth.empty()) return;

        // Smooth each subchannel's block of bins on its own. The channels repeat for every
        // (mode, detector), and each channel's subchannels share its binning.
        const size_t num_channel_blocks = config.m_num_modes * config.m_num_detectors * config.m_num_channels;
        size_t first_subchannel = 0;
        for (size_t channel_block = 0; channel_block < num_channel_blocks; ++channel_block) {
            const size_t channel = channel_block % config.m_num_channels;
            const size_t num_subchannels = config.m_num_subchannels[channel];
            const PROconfig::Binning &channel_bins = config.GetChannelVariableBins(channel_block, binning);
            const size_t block_size = channel_bins.NBins();
            std::vector<size_t> dims;
            for (size_t axis = 0; axis < channel_bins.NDim(); ++axis)
                dims.push_back(channel_bins.NBinsAlong(axis));

            for (size_t subchannel = 0; subchannel < num_subchannels; ++subchannel) {
                const size_t block_start = config.GetGlobalVariableBinStart(first_subchannel + subchannel, binning);
                if (block_size == 0 || block_start + block_size > (size_t)num_bins) continue;
                for (size_t knob : knobs_to_smooth) {
                    PROsmooth::SmoothBlock(ratios[knob].Spec().segment(block_start, block_size),
                                           weight.segment(block_start, block_size),
                                           cv_content.segment(block_start, block_size),
                                           dims, sigma_bins, true);
                }
            }
            first_subchannel += num_subchannels;
        }
    }

    void PROsyst::FillSpline(const PROconfig& config, const SystStruct& syst, bool unmirrored) {
        std::vector<PROspec> ratios;
        ratios.reserve(syst.p_multi_spec.size());

        bool found0 = false;
        int knob0_index = -1;  // Index of knobval=0 in ratios vector

        std::vector<float> knobvals;
        for (size_t i = 0; i < syst.p_multi_spec.size(); ++i) {
            if (syst.knobval[i] > 0 && !found0) {
                if (syst.force_0_cv && i > 0) {
                    // Ratio is linear interpolation of the two universes around 0, not cv/cv
                    // The force_0_cv division then removes the same universe to CV normalisation
                    // it removes for knobs that have a real universe at 0
                    const float k_lo = syst.knobval[i - 1], k_hi = syst.knobval[i];
                    const float t = (0.0f - k_lo) / (k_hi - k_lo);
                    PROspec r_lo = (*syst.p_multi_spec[i - 1]) / *syst.p_cv;
                    PROspec r_hi = (*syst.p_multi_spec[i]) / *syst.p_cv;
                    ratios.push_back(r_lo + (r_hi - r_lo) * t);
                    log<LOG_INFO>(L"%1% || systematic %2% has no universe at knob 0; inserting a knot there interpolated between knobvals %3% and %4%") % __func__ % syst.systname.c_str() % k_lo % k_hi;
                } else {
                    // Without force_0_cv there is no normalisation to remove, and with nothing
                    // below 0 to interpolate from: the knob-0 knot is the CV itself
                    log<LOG_DEBUG>(L"%1% || systematic %2% has no universe at knob 0; the inserted knob-0 knot is the CV (ratio 1)") % __func__ % syst.systname.c_str();
                    ratios.push_back(*syst.p_cv / *syst.p_cv);
                }
                knobvals.push_back(0);
                knob0_index = ratios.size() - 1;
                found0 = true;
            }
            if (syst.knobval[i] == 0) {
                found0 = true;
                knob0_index = ratios.size();  // Will be set after push_back below
            }

            ratios.push_back((*syst.p_multi_spec[i]) / *syst.p_cv);
            knobvals.push_back(syst.knobval[i]);
        }
        if (!found0) {
            log<LOG_DEBUG>(L"%1% || systematic %2% has only negative knobvals; the inserted knob-0 knot is the CV (ratio 1)") % __func__ % syst.systname.c_str();
            ratios.push_back(*syst.p_cv / *syst.p_cv);
            knobvals.push_back(0);
            knob0_index = ratios.size() - 1;
        }

        // If force_0_cv is set, normalize all ratios by the ratio at knob=0
        // This ensures that at shift=0, the spline returns exactly 1.0 (no change to CV)
        if (syst.force_0_cv && knob0_index >= 0) {
            log<LOG_INFO>(L"%1% || Applying force_0_cv normalization for systematic %2%") % __func__ % syst.systname.c_str();
            // IMPORTANT: Make a copy, not a reference! Otherwise we modify the divisor during the loop.
            PROspec ratio_at_0 = ratios[knob0_index];
            for (size_t i = 0; i < ratios.size(); ++i) {
                ratios[i] = ratios[i] / ratio_at_0;
            }
        }

        // If inflate is set, scale the spline shifts about 1 (ratio -> 1 + inflate*(ratio - 1))
        // before interpolation, inflating the uncertainty while keeping the no-shift value of 1 fixed.
        if (syst.inflate != 1.0f) {
            log<LOG_INFO>(L"%1% || Applying inflate=%2% to spline shifts for systematic %3%") % __func__ % syst.inflate % syst.systname.c_str();
            for (PROspec& ratio : ratios) {
                Eigen::VectorXf& v = ratio.Spec();
                v = (1.0f + syst.inflate * (v.array() - 1.0f)).matrix();
            }
        }

        const float smooth_sigma = SmoothingWidth(config, syst);
        if (smooth_sigma > 0.0f) {
            log<LOG_INFO>(L"%1% || Smoothing spline ratios for systematic %2% (Gaussian kernel, sigma = %3% bins)") % __func__ % syst.systname.c_str() % smooth_sigma;
            std::vector<Eigen::VectorXf> unsmoothed;
            for (const PROspec &ratio : ratios) unsmoothed.push_back(ratio.Spec());
            SmoothSplineRatios(config, syst.binning, *syst.p_cv, ratios, smooth_sigma);
            for (size_t knob = 0; knob < ratios.size(); ++knob) {
                const Eigen::VectorXf &smoothed = ratios[knob].Spec();
                const Eigen::Index bad_bin = PROsmooth::FirstInvalidSmoothed(unsmoothed[knob], smoothed);
                if (bad_bin < 0) continue;
                log<LOG_ERROR>(L"%1% || Smoothing (sigma = %2% bins) made systematic %3% invalid at knob %4%, bin %5%: ratio %6% before, %7% after. Use a smaller smooth= or smooth=\"0\".")
                    % __func__ % smooth_sigma % syst.systname.c_str() % knobvals[knob] % bad_bin % unsmoothed[knob](bad_bin) % smoothed(bad_bin);
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
        }

        // Check that we have a universe in addition to the CV
        if(ratios.size() < 2) {
            log<LOG_ERROR>(L"%1% || systematic %2% has only %3% spline knot(s) after adding the knob=0 point; at least one universe with a nonzero knobval is required to build a spline.") % __func__ % syst.systname.c_str() % ratios.size();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }

        int nbins = syst.p_cv->GetNbins();
        Spline spline;
        spline.bins = nbins;
        spline.segments_per_bin = knobvals.size(); 

        if(syst.knobval.size() != syst.p_multi_spec.size()){
            log<LOG_ERROR>(L"%1% || number of knobvals specified (%2%) does not match number of weight universes in file (%3%) for systematic %4%!") % __func__ % syst.knobval.size() % syst.p_multi_spec.size() % syst.systname.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }

        std::vector<SplineSegment> all_segments;

        for (int i = 0; i < nbins; ++i) {
            std::vector<SplineSegment> bin_segments;

            // This comment is copy-pasted from CAFAna:
            // This is cubic interpolation. For each adjacent set of four points we
            // determine coefficients for a cubic which will be the curve between the
            // center two. We constrain the function to match the two center points
            // and to have the right mean gradient at them. This causes this patch to
            // match smoothly with the next one along. The resulting function is
            // continuous and first and second differentiable. At the ends of the
            // range we fit a quadratic instead with only one constraint on the
            // slope. The coordinate conventions are that point y1 sits at x=0 and y2
            // at x=1. The matrices are simply the inverses of writing out the
            // constraints expressed above.


            if (ratios.size() < 3) {
                // Two knots, one of them 0: {0, k} or {-k, 0}. The line through them covers the side
                // with a universe; the other side of 0 is its mirror image, or its straight
                // continuation if unmirrored.
                const float y1 = ratios[0].GetBinContent(i);
                const float y2 = ratios[1].GetBinContent(i);
                // GetSplineShift evaluates each segment on x in [0,1], so the linear term is the rise across it
                if (knobvals[1] > 0) {
                    const float slope = (y2 - y1) / (knobvals[1] - knobvals[0]);
                    if(unmirrored)
                        bin_segments.push_back(SplineSegment{(float)(-knobvals[1]), {slope * (-knobvals[1]) + y1, y2 - y1, 0, 0}});
                    else
                        bin_segments.push_back(SplineSegment{(float)(-knobvals[1]), {y2, y1 - y2, 0, 0}});
                    bin_segments.push_back(SplineSegment{(float)knobvals[0], {slope * (float)knobvals[0] + y1, y2 - y1, 0, 0}});
                } else {
                    bin_segments.push_back(SplineSegment{(float)knobvals[0], {y1, y2 - y1, 0, 0}});
                    if(unmirrored)
                        bin_segments.push_back(SplineSegment{0.0f, {y2, y2 - y1, 0, 0}});
                    else
                        bin_segments.push_back(SplineSegment{0.0f, {y2, y1 - y2, 0, 0}});
                }
            } else {
                {
                    const float y1 = ratios[0].GetBinContent(i);
                    const float y2 = ratios[1].GetBinContent(i);
                    const float y3 = ratios[2].GetBinContent(i);
                    const Eigen::Vector3f v{y1, y2, (y3 - y1) / 2};
                    const Eigen::Matrix3f m{{1, -1, 1},
                        {-2, 2, -1},
                        {1, 0, 0}};
                    const Eigen::Vector3f res = m * v;
                    bin_segments.push_back(SplineSegment{(float)knobvals[0], {res(2), res(1), res(0), 0}});
                }
                for (unsigned int shiftIdx = 1; shiftIdx < ratios.size() - 2; ++shiftIdx) {
                    const float y0 = ratios[shiftIdx - 1].GetBinContent(i);
                    const float y1 = ratios[shiftIdx].GetBinContent(i);
                    const float y2 = ratios[shiftIdx + 1].GetBinContent(i);
                    const float y3 = ratios[shiftIdx + 2].GetBinContent(i);
                    const Eigen::Vector4f v{y1, y2, (y2 - y0) / 2, (y3 - y1) / 2};
                    const Eigen::Matrix4f m{{2, -2, 1, 1},
                        {-3, 3, -2, -1},
                        {0, 0, 1, 0},
                        {1, 0, 0, 0}};
                    const Eigen::Vector4f res = m * v;
                    float knobval = knobvals[shiftIdx];
                    if (!found0 && knobval >= 0)
                        knobval = knobvals[shiftIdx] == 1 ? 0 : knobvals[shiftIdx - 1];
                    bin_segments.push_back(SplineSegment{knobval, {res(3), res(2), res(1), res(0)}});
                }
                {
                    const float y4 = ratios[ratios.size() - 3].GetBinContent(i);
                    const float y5 = ratios[ratios.size() - 2].GetBinContent(i);
                    const float y6 = ratios[ratios.size() - 1].GetBinContent(i);
                    const Eigen::Vector3f vp{y5, y6, (y6 - y4) / 2};
                    const Eigen::Matrix3f mp{{-1, 1, -1},
                        {0, 0, 1},
                        {1, 0, 0}};
                    const Eigen::Vector3f resp = mp * vp;
                    bin_segments.push_back(SplineSegment{(float)knobvals[knobvals.size() - 2], {resp(2), resp(1), resp(0), 0}});
                }
            }

            all_segments.insert(all_segments.end(), bin_segments.begin(), bin_segments.end());
        }

        // If all bins have the same number of segments, keep as knobvals.size(); else update
        spline.segments_per_bin = all_segments.size() / nbins;
        spline.segments = std::move(all_segments);
        // {-k, 0}: the last segment is the mirror side [0, k].
        spline.knot_hi = (knobvals.size() == 2 && knobvals[1] <= 0) ? -knobvals[0] : knobvals.back();

        syst_map[syst.systname] = {splines.size(), SystType::Spline};
        splines.push_back(std::move(spline));
        spline_names.push_back(syst.systname);
        spline_lo.push_back(knobvals[0]);
        spline_hi.push_back(knobvals.back());
        spline_has_restrict.push_back(syst.has_restrict);
        spline_restrict_lo.push_back(syst.restrict_lo);
        spline_restrict_hi.push_back(syst.restrict_hi);
        spline_binnings.push_back(syst.binning);
        spline_prior_types.push_back(SplinePriorType::Gaussian);

    }

    void PROsyst::FillBinnedUnconstrainedSplines(const PROconfig& config, const SystStruct& syst) {
        const int binning = syst.binning;
        if(binning < 0 || binning >= (int)config.m_num_variable_bins_total.size()) {
            log<LOG_ERROR>(L"%1% || binned_unconstrained systematic '%2%' has invalid binning index %3%.") % __func__ % syst.systname.c_str() % binning;
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        const int nbins = (int)config.m_num_variable_bins_total[binning];
        if(!syst.has_restrict || !(syst.restrict_lo < 0.0f && syst.restrict_hi > 0.0f)) {
            log<LOG_ERROR>(L"%1% || binned_unconstrained systematic '%2%' needs a parameter range that contains 0 (CV), got [%3%, %4%].")
                % __func__ % syst.systname.c_str() % syst.restrict_lo % syst.restrict_hi;
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        const float theta_lo = syst.restrict_lo;
        const float theta_hi = syst.restrict_hi;

        // Group the free global bins by their LOCAL bin index within their subchannel: one
        // parameter per local bin, shared by every matched subchannel.
        std::map<int, std::vector<int>> bins_by_local;
        for(int g : syst.norm_bins) {
            if(g < 0 || g >= nbins) {
                log<LOG_ERROR>(L"%1% || binned_unconstrained systematic '%2%' lists global bin %3% outside variable %4% (%5% bins).") % __func__ % syst.systname.c_str() % g % binning % nbins;
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            size_t is = config.GetSubchannelIndexFromVariableGlobalBin((size_t)g, (size_t)binning);
            size_t start = config.GetGlobalVariableBinStart(is, (size_t)binning);
            bins_by_local[g - (int)start].push_back(g);
        }
        if(bins_by_local.empty()) {
            log<LOG_ERROR>(L"%1% || binned_unconstrained systematic '%2%' frees no bins at all.") % __func__ % syst.systname.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        const int nlocal = bins_by_local.rbegin()->first + 1;

        // Knots: roughly unit spacing on both sides of 0, with 0 itself always a knot and the
        // outermost knots exactly at the parameter range. The response is exactly linear, so
        // the knot placement only matters for GetSplineShift's per-segment normalisation (which
        // assumes a following knot).
        const int n_lo = std::max(1, (int)std::lround(-theta_lo));
        const int n_hi = std::max(2, (int)std::lround(theta_hi));
        std::vector<float> knots;
        knots.reserve(n_lo + n_hi + 1);
        for(int k = 0; k < n_lo; ++k) knots.push_back(theta_lo + k * (-theta_lo) / n_lo);
        knots.push_back(0.0f);
        for(int k = 1; k < n_hi; ++k) knots.push_back(k * theta_hi / n_hi);
        knots.push_back(theta_hi);
        const int nseg = (int)knots.size() - 1;

        for(int j = 0; j < nlocal; ++j) {
            auto it = bins_by_local.find(j);
            const std::vector<int> owned = it == bins_by_local.end() ? std::vector<int>{} : it->second;
            std::vector<char> is_owned(nbins, 0);
            for(int g : owned) is_owned[g] = 1;

            Spline spline;
            spline.bins = nbins;
            spline.segments_per_bin = nseg;
            spline.segments.reserve((size_t)nbins * nseg);
            for(int b = 0; b < nbins; ++b) {
                for(int s = 0; s < nseg; ++s) {
                    const float knot = knots[s];
                    const float width = knots[s + 1] - knots[s];
                    if(is_owned[b]) spline.segments.push_back(SplineSegment{knot, {1.0f + knot, width, 0.0f, 0.0f}});
                    else            spline.segments.push_back(SplineSegment{knot, {1.0f, 0.0f, 0.0f, 0.0f}});
                }
            }

            spline.knot_hi = theta_hi;
            const std::string child = syst.systname + "_bin" + std::to_string(j);
            syst_map[child] = {splines.size(), SystType::Spline};
            splines.push_back(std::move(spline));
            spline_names.push_back(child);
            spline_lo.push_back(theta_lo);
            spline_hi.push_back(theta_hi);
            spline_has_restrict.push_back(true);
            spline_restrict_lo.push_back(theta_lo);
            spline_restrict_hi.push_back(theta_hi);
            spline_binnings.push_back(binning);
            spline_prior_types.push_back(SplinePriorType::Uniform);
            spline_is_pre_migration.push_back(config.has_flux_tag(child));
            ++n_splines;
            log<LOG_DEBUG>(L"%1% || binned_unconstrained: spline '%2%' frees %3% global bins of variable %4%, parameter range [%5%, %6%], %7% segments per bin")
                % __func__ % child.c_str() % owned.size() % binning % theta_lo % theta_hi % nseg;
        }
        log<LOG_INFO>(L"%1% || binned_unconstrained systematic '%2%' expanded into %3% free per-bin splines (%2%_bin0..%2%_bin%4%) in binning %5%")
            % __func__ % syst.systname.c_str() % nlocal % (nlocal - 1) % binning;
    }

    void PROsyst::FillSplinesFromCovariance(const SystStruct& syst) {
        Eigen::MatrixXf frac_cov = PROsyst::GenerateFracCovarMatrix(syst);
        FillSplinesFromCovarianceMatrix(frac_cov, syst);
    }

    void PROsyst::FillSplinesFromCovarianceMatrix(Eigen::MatrixXf frac_cov, const SystStruct& syst, SplinePriorType prior, float knob_lo, float knob_hi) {
        RegisterCovarianceSplines(DecomposeCovarianceForSplines(std::move(frac_cov), syst), syst, prior, knob_lo, knob_hi);
    }

    PROsyst::CovSplineDecomp PROsyst::DecomposeCovariance(Eigen::MatrixXf frac_cov, int num_decomp_knobs, bool build_residual) {
        CovSplineDecomp d;
        d.pre_symm_asymmetry = (frac_cov - frac_cov.transpose()).norm();
        frac_cov = 0.5f * (frac_cov + frac_cov.transpose());
        const int nbins = (int)frac_cov.rows();

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(frac_cov.cast<double>());
        if(solver.info() != Eigen::Success) throw std::runtime_error("eigendecomposition failed");
        const Eigen::VectorXd &evals = solver.eigenvalues();  // ascending
        Eigen::MatrixXd evecs = solver.eigenvectors();
        // An eigenvector's sign is arbitrary: fix it, so a knob's direction does not depend on the solver.
        for(int k = 0; k < nbins; ++k) {
            Eigen::Index imax = 0;
            evecs.col(k).cwiseAbs().maxCoeff(&imax);
            if(evecs(imax, k) < 0.0) evecs.col(k) = -evecs.col(k);
        }

        const double lmax = nbins > 0 ? std::max(evals(nbins - 1), 0.0) : 0.0;
        // The input is stored in float, so anything below nbins * eps_float of the largest
        // eigenvalue can be rounding noise and never becomes a knob.
        const double knob_tol = std::max(kKnobRelTol, nbins * (double)std::numeric_limits<float>::epsilon()) * lmax;
        int n_eligible = 0;
        while(n_eligible < nbins && evals(nbins - 1 - n_eligible) > knob_tol) ++n_eligible;
        const int K = (num_decomp_knobs > 0 && num_decomp_knobs < n_eligible) ? num_decomp_knobs : n_eligible;

        for(int i = nbins - 1; i >= 0; --i) {
            const double lambda = evals(i);
            if(nbins - 1 - i < K) { d.kept.push_back(i); d.trace_kept += lambda; }
            else if(lambda > 0.0) { d.residual.push_back(i); d.trace_residual += lambda; }
            else d.noise -= lambda;
        }
        d.trace = d.trace_kept + d.trace_residual;
        // Modes that could have been knobs are real. A residual made only of smaller modes is kept
        // unless it is no larger than the noise the negative eigenvalues measure.
        const double noise_floor = 10.0 * d.noise + nbins * std::numeric_limits<double>::epsilon() * lmax;
        d.residual_significant = !d.residual.empty() && (K < n_eligible || d.trace_residual > noise_floor);

        if(build_residual && d.residual_significant) {
            Eigen::MatrixXd vr(nbins, (Eigen::Index)d.residual.size());
            Eigen::VectorXd lr((Eigen::Index)d.residual.size());
            for(size_t m = 0; m < d.residual.size(); ++m) {
                vr.col((Eigen::Index)m) = evecs.col(d.residual[m]);
                lr((Eigen::Index)m) = evals(d.residual[m]);
            }
            const Eigen::MatrixXd r = vr * lr.asDiagonal() * vr.transpose();
            d.residual_cov = (0.5 * (r + r.transpose())).cast<float>();
        }
        d.eigvals = evals.cast<float>();
        d.eigvecs = evecs.cast<float>();
        d.frac_cov = std::move(frac_cov);
        return d;
    }

    PROsyst::CovSplineDecomp PROsyst::DecomposeCovarianceForSplines(Eigen::MatrixXf frac_cov, const SystStruct& syst) const {
        if(shape_only && shape_blocks.count(syst.binning < 0 ? other_index : syst.binning)) {
            // Shape-only: decompose the per-channel SHAPE part of the matrix, taken about the
            // physical null prediction, so no knob is spent on (or left free along) a pure
            // channel normalisation the shape-only chi^2 cannot see.
            const Eigen::MatrixXf R = ShapeProjector(shapeBlocksFor(syst), shapeNominalFor(syst));
            frac_cov = R * frac_cov * R.transpose();
        }
        // The residual is registered only when this PROsyst's binning matches the systematic's,
        // mirroring external_covariance: covmat entries are summed assuming a common dimension,
        // while the splines stay binning-tagged and are safe across variables.
        const bool want_residual = syst.include_resid_cov && other_index == syst.binning;
        CovSplineDecomp d;
        try {
            d = DecomposeCovariance(std::move(frac_cov), syst.num_decomp_knobs, want_residual);
        } catch(const std::exception &) {
            log<LOG_ERROR>(L"%1% || Eigendecomposition failed for covariance_to_spline systematic %2%") % __func__ % syst.systname.c_str();
            exit(EXIT_FAILURE);
        }
        if(d.residual_cov.size() > 0) {
            toFiniteMatrix(d.residual_cov);
            d.residual_corr = GenerateCorrMatrix(d.residual_cov);
        }
        return d;
    }

    void PROsyst::RegisterCovarianceSplines(CovSplineDecomp &&d, const SystStruct& syst, SplinePriorType prior, float knob_lo, float knob_hi) {
        const int nbins = d.frac_cov.rows();
        const int K = static_cast<int>(d.kept.size());
        if(K == 0) {
            log<LOG_WARNING>(L"%1% || covariance_to_spline systematic %2% has no positive-eigenvalue modes; skipping.") % __func__ % syst.systname.c_str();
            return;
        }
        const Eigen::VectorXf &eigvals = d.eigvals;
        const Eigen::MatrixXf &eigvecs = d.eigvecs;
        const std::vector<int> &kept_indices = d.kept;
        const std::vector<int> &residual_indices = d.residual;

        // Where the variance of this systematic goes: knobs, the smaller modes, and rounding noise.
        const double percent = d.trace > 0.0 ? 100.0 / d.trace : 0.0;
        log<LOG_INFO>(L"%1% || covariance_to_spline %2%: %3% knob(s) of %4% bins carry %5%%% of the variance (largest eigenvalue %6%, smallest knob %7%); %8% smaller mode(s) carry %9%%%; rounding noise %10%%%.")
            % __func__ % syst.systname.c_str() % K % nbins % (d.trace_kept * percent) % eigvals(nbins - 1) % eigvals(kept_indices[K - 1])
            % static_cast<int>(residual_indices.size()) % (d.trace_residual * percent) % (d.noise * percent);

        // Knob range and knots. Gaussian (covariance_to_spline): the historical unit knots at
        // -3..2 with box [-3, 3]. Uniform (covariance_to_spline_uniform): the knob floats freely
        // inside [knob_lo, knob_hi] (sigma units of the mode), so the knots span that box with
        // roughly unit spacing, 0 always a knot and the segment containing 0 never the last one.
        const bool uniform = (prior == SplinePriorType::Uniform);
        if(uniform && !(knob_lo < 0.0f && knob_hi > 0.0f)) {
            log<LOG_ERROR>(L"%1% || covariance_to_spline_uniform systematic %2% needs a knob range containing 0 (CV), got [%3%, %4%].") % __func__ % syst.systname.c_str() % knob_lo % knob_hi;
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        const float lo = uniform ? knob_lo : -3.0f;
        const float hi = uniform ? knob_hi :  3.0f;
        std::vector<float> knots;
        if(uniform) {
            const int n_lo = std::max(1, (int)std::lround(-lo));
            const int n_hi = std::max(2, (int)std::lround(hi));
            for(int k = 0; k < n_lo; ++k) knots.push_back(lo + k * (-lo) / n_lo);
            knots.push_back(0.0f);
            for(int k = 1; k < n_hi; ++k) knots.push_back(k * hi / n_hi);
        } else {
            for(int s = 0; s < 6; ++s) knots.push_back(static_cast<float>(s - 3)); // -3..2
        }
        const int n_segments = (int)knots.size();
        auto seg_width = [&](int s) { return (s + 1 < n_segments ? knots[s + 1] : hi) - knots[s]; };

        Cov2SplineDebugInfo dbg;
        dbg.pre_symm_asymmetry = d.pre_symm_asymmetry;
        dbg.kept_indices = kept_indices;
        dbg.binning = syst.binning;
        dbg.knob_names.reserve(K);

        for(int k = 0; k < K; ++k) {
            const int ev_idx = kept_indices[k];
            const float lambda = eigvals(ev_idx);
            const float sqrt_lambda = std::sqrt(lambda);
            const Eigen::VectorXf vec = eigvecs.col(ev_idx);

            // Per-bin fractional response to knob x is: alpha_b * x, where alpha_b = sqrt(lambda) * vec[b].
            // Full ratio: f_b(x) = 1 + alpha_b * x.
            // Represent as linear segments over the knots above; GetSplineShift normalises each
            // segment to unit width, so the slope coefficient is alpha * width.
            Spline spline;
            spline.bins = nbins;
            spline.segments_per_bin = n_segments;
            spline.segments.reserve(static_cast<size_t>(nbins) * n_segments);
            for(int b = 0; b < nbins; ++b) {
                const float alpha = sqrt_lambda * vec(b);
                for(int s = 0; s < n_segments; ++s) {
                    const float knot = knots[s];
                    const float c0 = 1.0f + alpha * knot;
                    const float c1 = alpha * seg_width(s);
                    spline.segments.push_back(SplineSegment{knot, {c0, c1, 0.0f, 0.0f}});
                }
            }

            spline.knot_hi = hi;
            const std::string knob_name = syst.systname + "_decomp_knob_" + std::to_string(k);
            syst_map[knob_name] = {splines.size(), SystType::Spline};
            splines.push_back(std::move(spline));
            spline_names.push_back(knob_name);
            spline_prior_types.push_back(prior);
            spline_lo.push_back(lo);
            spline_hi.push_back(hi);
            // Keep the restrict bookkeeping vectors the SAME length as splines/spline_lo,
            // otherwise per-spline loops (e.g. pseudo-experiment throws) read OOB. Uniform knobs
            // are bounded by their box (fitter and throws both honour restrict).
            spline_has_restrict.push_back(uniform);
            spline_restrict_lo.push_back(lo);
            spline_restrict_hi.push_back(hi);
            spline_binnings.push_back(syst.binning);
            dbg.knob_names.push_back(knob_name);
            ++n_splines;
        }

        if(d.residual_cov.size() > 0) {
            const std::string resid_name = syst.systname + "_resid_cov";
            syst_map[resid_name] = {covmat.size(), SystType::Covariance};
            covmat.push_back(d.residual_cov);
            corrmat.push_back(std::move(d.residual_corr));
            covar_names.push_back(resid_name);
            ++n_covar;

            dbg.has_residual = true;
            dbg.n_residual_modes = static_cast<int>(residual_indices.size());
            dbg.residual_cov = std::move(d.residual_cov);
            dbg.residual_cov_name = resid_name;

            log<LOG_INFO>(L"%1% || covariance_to_spline %2%: retained %3% residual mode(s) as covariance %4%")
                % __func__ % syst.systname.c_str() % dbg.n_residual_modes % resid_name.c_str();
        } else if(!residual_indices.empty()) {
            if(!d.residual_significant) {
                log<LOG_INFO>(L"%1% || covariance_to_spline %2%: the %3% smaller mode(s) are no larger than the input's rounding noise and are left out.")
                    % __func__ % syst.systname.c_str() % static_cast<int>(residual_indices.size());
            } else if(!syst.include_resid_cov) {
                log<LOG_WARNING>(L"%1% || covariance_to_spline %2%: the residual is not kept (include_resid_cov=\"false\" / --projector-drop-residual), dropping %3% mode(s) that carry %4%%% of this systematic's variance.")
                    % __func__ % syst.systname.c_str() % static_cast<int>(residual_indices.size()) % (d.trace_residual * percent);
            } else {
                log<LOG_INFO>(L"%1% || covariance_to_spline %2%: residual covariance not registered for binning %3% (built only at the systematic's binning %4%)")
                    % __func__ % syst.systname.c_str() % other_index % syst.binning;
            }
        }

        dbg.original_frac_cov = std::move(d.frac_cov);
        dbg.eigenvalues = std::move(d.eigvals);
        dbg.eigenvectors = std::move(d.eigvecs);
        cov2spline_debug_info[syst.systname] = std::move(dbg);
    }

    float PROsyst::GetSplineShift(std::string name, float shift, int bin) const {
        if(syst_map.count(name) == 0) {
            log<LOG_ERROR>(L"%1% || Unrecognized systematic %2%") % __func__ % name.c_str();
            return 1;
        }
        return GetSplineShift(syst_map.at(name).first, shift, bin);
    }

    PROspec PROsyst::GetSplineShiftedSpectrum(const PROconfig& config, const PROpeller& prop, std::string name, float shift) const {
        int nbins = config.m_num_variable_bins_total[other_index];
        int binning = spline_binnings[syst_map.at(name).first];
        PROspecAccumulator ret(nbins);
        for(size_t i = 0; i < prop.NEvent(); ++i) {
            const int spline_bin = prop.VariableBinIndex(binning, i);
            const int reco_bin = prop.VariableBinIndex(other_index, i);
            if(reco_bin < 0) continue;
            ret.Fill(reco_bin, (spline_bin < 0 ? 1.0f : GetSplineShift(name, shift, spline_bin)) * prop.added_weights[i]);
        }
        return ret.ToPROspec();
    }

    PROspec PROsyst::GetSplineShiftedSpectrum(const PROconfig& config, const PROpeller& prop, int syst_num, float shift) const {
        int nbins = config.m_num_variable_bins_total[other_index];
        int binning = spline_binnings[syst_num];
        PROspecAccumulator ret(nbins);
        for(size_t i = 0; i < prop.NEvent(); ++i) {
            const int spline_bin = prop.VariableBinIndex(binning, i);
            const int reco_bin = prop.VariableBinIndex(other_index, i);
            if(reco_bin < 0) continue;
            ret.Fill(reco_bin, (spline_bin < 0 ? 1.0f : GetSplineShift(syst_num, shift, spline_bin)) * prop.added_weights[i]);
        }
        return ret.ToPROspec();
    }

    PROspec PROsyst::GetSplineShiftedSpectrum(const PROconfig& config, const PROpeller& prop, std::vector<std::string> names, std::vector<float> shifts) const {
        assert(names.size() == shifts.size());
        int nbins = config.m_num_variable_bins_total[other_index];
        PROspecAccumulator ret(nbins);
        for(size_t i = 0; i < prop.NEvent(); ++i) {
            const int reco_bin = prop.VariableBinIndex(other_index, i);
            if(reco_bin < 0) continue;
            float weight = 1;
            for(size_t j = 0; j < names.size(); ++j) {
                int binning = spline_binnings[syst_map.at(names[j]).first];
                const int spline_bin = prop.VariableBinIndex(binning, i);
                if(spline_bin >= 0) weight *= GetSplineShift(names[j], shifts[j], spline_bin);
            }
            ret.Fill(reco_bin, weight * prop.added_weights[i]);
        }
        return ret.ToPROspec();
    }

    PROspec PROsyst::GetSplineShiftedSpectrum(const PROconfig& config, const PROpeller& prop, std::vector<int> syst_nums, std::vector<float> shifts) const {
        assert(syst_nums.size() == shifts.size());
        int nbins = config.m_num_variable_bins_total[other_index];
        PROspecAccumulator ret(nbins);
        for(size_t i = 0; i < prop.NEvent(); ++i) {
            const int reco_bin = prop.VariableBinIndex(other_index, i);
            if(reco_bin < 0) continue;
            float weight = 1;
            for(size_t j = 0; j < syst_nums.size(); ++j) {
                int binning = spline_binnings[syst_nums[j]];
                const int spline_bin = prop.VariableBinIndex(binning, i);
                if(spline_bin >= 0) weight *= GetSplineShift(syst_nums[j], shifts[j], spline_bin);
            }
            ret.Fill(reco_bin, weight * prop.added_weights[i]);
        }
        return ret.ToPROspec();
    }

    PROspec PROsyst::GetSplineShiftedSpectrum(const PROconfig& config, const PROpeller& prop, std::vector<float> shifts) const {
        assert(shifts.size() == splines.size());
        int nbins = config.m_num_variable_bins_total[other_index];
        PROspecAccumulator ret(nbins);
        const Eigen::Map<const Eigen::VectorXf> shift_vec(shifts.data(), shifts.size());
        for(size_t i = 0; i < prop.NEvent(); ++i) {
            const int reco_bin = prop.VariableBinIndex(other_index, i);
            if(reco_bin < 0) continue;
            float weight = 1;
            for(size_t j = 0; j < shifts.size(); ++j) {
                int binning = spline_binnings[j];
                const int spline_bin = prop.VariableBinIndex(binning, i);
                if(spline_bin >= 0) weight *= GetSplineFactor(j, shift_vec, spline_bin);
            }
            ret.Fill(reco_bin, weight * prop.added_weights[i]);
        }
        return ret.ToPROspec();
    }

    Eigen::MatrixXf PROsyst::GrabMatrix(const std::string& sys) const{
        if(syst_map.find(sys) != syst_map.end())
            return covmat.at(syst_map.at(sys).first);	
        else{
            log<LOG_ERROR>(L"%1% || Systematic you asked for : %2% doesn't have matrix saved yet..") % __func__ % sys.c_str();
            log<LOG_ERROR>(L"%1% || Return empty matrix .") % __func__ ;
            return Eigen::MatrixXf();
        }
    }

    Eigen::MatrixXf PROsyst::GrabCorrMatrix(const std::string& sys) const{
        if(syst_map.find(sys) != syst_map.end())
            return corrmat.at(syst_map.at(sys).first);	
        else{
            log<LOG_ERROR>(L"%1% || Systematic you asked for : %2% doesn't have matrix saved yet..") % __func__ % sys.c_str();
            log<LOG_ERROR>(L"%1% || Return empty matrix .") % __func__ ;
            return Eigen::MatrixXf();
        }
    }

    Spline PROsyst::GrabSpline(const std::string& sys) const{
        if(syst_map.find(sys) != syst_map.end())
            return splines.at(syst_map.at(sys).first);	
        else{
            log<LOG_ERROR>(L"%1% || Systematic you asked for : %2% doesn't have spline saved yet..") % __func__ % sys.c_str();
            return {};
        }
    }

    PROsyst::SystType PROsyst::GetSystType(const std::string &syst) const {
        return syst_map.at(syst).second;
    }

    Eigen::MatrixXf PROsyst::DecomposeFractionalCovariance(const PROconfig &config, const Eigen::VectorXf &cv_vec) const {
        // Spline-only (no covariance systs): fractional_covariance is the
        // ctor's all-zero placeholder, which has no eigenvalue above
        // tolerance. A zero factor is the correct no-op throw shift.
        if(n_covar == 0) {
            size_t nbins = config.m_num_variable_bins_total_collapsed[other_index < 0 ? (int)config.i_prime : other_index];
            return Eigen::MatrixXf::Zero(nbins, nbins);
        }
        // The mutable last_decomp_* cache is written from this const method;
        // metric clones and throw helpers share PROsyst objects across
        // threads, so guard the cache. Function-local mutex keeps PROsyst
        // copyable; contention is irrelevant on this cold path (the
        // eigendecomposition below dominates).
        static std::mutex decomp_cache_mutex;
        {
            std::lock_guard<std::mutex> lk(decomp_cache_mutex);
            if(cv_vec.size() == last_decomp_spec.size() && cv_vec == last_decomp_spec)
                return last_decomp_mat;
        }
        Eigen::MatrixXf full_cov = cv_vec.asDiagonal() * fractional_covariance * cv_vec.asDiagonal();
        Eigen::MatrixXf coll = other_index < 0 ? CollapseMatrix(config, full_cov) : CollapseMatrix(config, full_cov, other_index);
        Eigen::MatrixXf L = PSDSquareRoot(coll, __func__);

        {
            std::lock_guard<std::mutex> lk(decomp_cache_mutex);
            last_decomp_spec = cv_vec;
            last_decomp_mat = L;
        }
        return L;
    }

    Eigen::MatrixXf PROsyst::DecomposeFractionalCovarianceFull(const PROconfig &config, const Eigen::VectorXf &cv_vec) const {
        (void)config;
        // Spline-only: same zero-factor short-circuit as the collapsed version above.
        if(n_covar == 0)
            return Eigen::MatrixXf::Zero(cv_vec.size(), cv_vec.size());
        // Same cache/mutex pattern as DecomposeFractionalCovariance above.
        static std::mutex decomp_full_cache_mutex;
        {
            std::lock_guard<std::mutex> lk(decomp_full_cache_mutex);
            if(cv_vec.size() == last_decomp_full_spec.size() && cv_vec == last_decomp_full_spec)
                return last_decomp_full_mat;
        }
        Eigen::MatrixXf full_cov = cv_vec.asDiagonal() * fractional_covariance * cv_vec.asDiagonal();
        Eigen::MatrixXf sampler = PSDSquareRoot(full_cov, __func__);

        {
            std::lock_guard<std::mutex> lk(decomp_full_cache_mutex);
            last_decomp_full_spec = cv_vec;
            last_decomp_full_mat = sampler;
        }
        return sampler;
    }

    void PROsyst::PrintSplines(){
        std::cout << "=== NEW FLAT SPLINE STRUCTURE ===\n";
        for (size_t spline_idx = 0; spline_idx < splines.size(); ++spline_idx) {
            const auto &spline = splines[spline_idx];
            std::cout << "Spline #" << spline_idx << ":\n";
            for (int bin_idx = 0; bin_idx < spline.bins; ++bin_idx) {
                std::cout << "  Bin " << bin_idx << ":\n";
                for (int seg_idx = 0; seg_idx < spline.segments_per_bin; ++seg_idx) {
                    const auto &seg = spline.segments[bin_idx * spline.segments_per_bin + seg_idx];
                    std::cout << std::fixed << std::setprecision(4)
                        << "    Segment " << seg_idx
                        << ": knot=" << seg.knot
                        << ", coeffs=[";
                    for (int c = 0; c < 4; ++c) {
                        std::cout << seg.coeffs[c];
                        if (c < 3) std::cout << ", ";
                    }
                    std::cout << "]\n";
                }
            }
        }
    }

};
