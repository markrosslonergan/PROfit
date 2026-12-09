#include "PROcreate.h"
#include <mutex>
#include "PROparallel.h"
#include "PROdata.h"
#include "PROlog.h"
#include "PROpeller.h"
#include "PROtocall.h"
#include "TTree.h"
#include "TFile.h"
#include "TFriendElement.h"
#include "TChain.h"
#include "TLeaf.h"
#include "TBranch.h"
#include "TTreeFormula.h"
#include <Eigen/Eigen>
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <regex>
namespace PROfit {



    void saveSystStructVector(const std::vector<std::vector<SystStruct>> &structs, const std::string &filename) {
        std::ofstream ofs(filename, std::ios::binary);
        boost::archive::binary_oarchive oa(ofs);
        oa & structs;  
    }

    void loadSystStructVector(std::vector<std::vector<SystStruct>> &structs, const std::string &filename) {
        std::ifstream ifs(filename, std::ios::binary);
        boost::archive::binary_iarchive ia(ifs);
        ia & structs;
    }

    void saveDetVarProps(const std::map<std::string, PROpeller>& props, uint32_t detvar_hash, const std::string& filename) {
        auto start = std::chrono::high_resolution_clock::now();
        std::ofstream ofs(filename, std::ios::binary);
        if(!ofs.is_open()) {
            log<LOG_ERROR>(L"%1% || ERROR: Could not open file for writing: %2%") % __func__ % filename.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        boost::archive::binary_oarchive oa(ofs);
        oa & detvar_hash;
        oa & props;
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        log<LOG_INFO>(L"%1% || Saved combined DetVar props (%2% entries) to %3% in %4% seconds") % __func__ % props.size() % filename.c_str() % elapsed.count();
    }

    uint32_t loadDetVarProps(std::map<std::string, PROpeller>& props, const std::string& filename) {
        auto start = std::chrono::high_resolution_clock::now();
        std::ifstream ifs(filename, std::ios::binary);
        if(!ifs.is_open()) {
            log<LOG_ERROR>(L"%1% || ERROR: Could not open file for reading: %2%") % __func__ % filename.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }
        boost::archive::binary_iarchive ia(ifs);
        uint32_t detvar_hash;
        ia & detvar_hash;
        ia & props;
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        log<LOG_INFO>(L"%1% || Loaded combined DetVar props (%2% entries) from %3% in %4% seconds") % __func__ % props.size() % filename.c_str() % elapsed.count();
        return detvar_hash;
    }


    std::string convertToXRootD(std::string fname_orig){
        std::string fname_use = fname_orig;
        // Search for "/pnfs" directly: testing for "pnfs" but erasing at
        // find("/pnfs") threw std::out_of_range for paths containing "pnfs"
        // without the leading slash.
        const std::string p = "/pnfs";
        std::string::size_type i = fname_orig.find(p);
        if(i != std::string::npos){
            fname_orig.erase(i, p.length());
            fname_use = "root://fndca1.fnal.gov:1094/pnfs/fnal.gov/usr"+fname_orig;
        }
        return fname_use;
    }

    // Build the main TChain (and its friend TChains, entry-aligned on the same file
    // list) for MCFile fid. The filename= attribute may be a single file, a TChain
    // wildcard (anything containing ".root" is handed to TChain::Add, which expands
    // globs itself, in alphabetical order), or a text filelist (one path per line).
    // Friend bookkeeping is indexed per MCFile (see PROconfig.h) so several <MCFile>
    // blocks may share one filename/wildcard string.
    // Fills chain + friendChains (caller owns/deletes both) and returns the entry count.
    static long int buildMCFileChain(const PROconfig &inconfig, int fid, bool useXrootD,
            TChain *&chain, std::vector<TChain*> &friendChains){

        const auto& fn = inconfig.m_mcgen_file_name.at(fid);
        const auto& friend_treenames = inconfig.m_mcgen_file_friend_treename_map.at(fid);

        std::vector<std::string> filesForChain;

        if (fn.find(".root") != std::string::npos) {
            log<LOG_INFO>(L"%1% || Starting a (single) TChain, loading file %2%") % __func__  % fn.c_str();
            filesForChain.push_back(useXrootD ? convertToXRootD(fn) : fn);
        }else{
            log<LOG_INFO>(L"%1% || Starting a TChain, loading from filelist %2%") % __func__  % fn.c_str();
            std::ifstream infile(fn.c_str());
            if (!infile) {
                log<LOG_ERROR>(L"%1% || Failed to open input filelist %2%") % __func__  % fn.c_str();
                exit(EXIT_FAILURE);
            }

            std::string line;
            while (std::getline(infile, line)) {
                if(useXrootD) line = convertToXRootD(line);
                log<LOG_INFO>(L"%1% || Loading file %2% into TChain") %__func__ % line.c_str();
                filesForChain.push_back(line);
            }

            infile.close();
        }

        chain = new TChain(inconfig.m_mcgen_tree_name.at(fid).c_str());
        friendChains.assign(friend_treenames.size(), nullptr);
        for (size_t k = 0; k < friend_treenames.size(); k++)
            friendChains[k] = new TChain(friend_treenames[k].c_str());

        // TChain::Add returns the number of files connected: 1 for a plain path,
        // the match count for a wildcard. A wildcard matching nothing (or an empty
        // filelist) would otherwise sail on to an empty chain and a segfault/empty
        // spectrum far from the real problem, so make it fatal here.
        int files_added = 0;
        for(auto &file: filesForChain){
            files_added += chain->Add(file.c_str());
            for (size_t k = 0; k < friend_treenames.size(); k++) {
                log<LOG_DEBUG>(L"%1% || Adding friend tree %2% from file %3%") % __func__ % friend_treenames[k].c_str() % file.c_str();
                friendChains[k]->Add(file.c_str());
            }
        }
        if(files_added == 0){
            log<LOG_ERROR>(L"%1% || ERROR: MCFile filename '%2%' matched NO files (wildcard did not expand to anything, or the filelist is empty). Check the path/pattern.") % __func__ % fn.c_str();
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }

        for (size_t k = 0; k < friendChains.size(); k++) {
            log<LOG_DEBUG>(L"%1% || Adding friend chain %2% to main chain %3%") % __func__ % k % fid;
            chain->AddFriend(friendChains[k]);
        }

        long int nentries = (long int)chain->GetEntries();
        log<LOG_INFO>(L"%1% || MCFile %2%: %3% file(s), %4% total entries") % __func__ % fid % files_added % nentries;
        if(nentries == 0)
            log<LOG_WARNING>(L"%1% || MCFile %2% ('%3%') has ZERO entries -- spectra from it will be empty.") % __func__ % fid % fn.c_str();
        return nentries;
    }


    void SystStruct::CleanSpecs(){
        if(p_cv)  p_cv.reset();
        p_multi_spec.clear();
        fill_sums.reset();
        return;
    }

    void SystStruct::CreateSpecs(int num_bins){
        this->CleanSpecs();
        log<LOG_DEBUG>(L"%1% || Creating multi-universe spectrum with dimension (%2% x %3%)") % __func__ % n_univ % num_bins;

        p_cv = std::make_shared<PROspec>(num_bins);
        for(int i = 0; i != n_univ; ++i){
            p_multi_spec.push_back(std::make_shared<PROspec>(num_bins));
        }
        return;
    }


    const PROspec& SystStruct::CV() const{
        return *p_cv;
    }

    const PROspec& SystStruct::Variation(int universe) const{
        return *(p_multi_spec.at(universe));
    }

    void SystStruct::StartFill(){
        fill_sums = std::make_shared<FillSums>(p_cv->GetNbins(), (int)p_multi_spec.size());
    }

    void SystStruct::FillCV(int global_bin, float event_weight){
        fill_sums->cv.Fill(global_bin, event_weight);
    }

    void SystStruct::FillUniverse(int universe, int global_bin, float event_weight){
        if(universe < 0 || universe >= fill_sums->universes.cols())
            throw std::out_of_range("SystStruct::FillUniverse: universe " + std::to_string(universe) + " of " + systname);
        fill_sums->universes(global_bin, universe) += event_weight;
    }

    void SystStruct::AddFillSums(const SystStruct &other){
        if(!fill_sums || !other.fill_sums) return;
        fill_sums->cv.Add(other.fill_sums->cv);
        fill_sums->universes += other.fill_sums->universes;
    }

    void SystStruct::FinishFill(){
        if(!fill_sums) return;
        p_cv = std::make_shared<PROspec>(fill_sums->cv.ToPROspec());
        const Eigen::Index nbins = fill_sums->universes.rows();
        for(size_t u = 0; u < p_multi_spec.size(); ++u)
            p_multi_spec[u] = std::make_shared<PROspec>(Eigen::VectorXf(fill_sums->universes.col(u).cast<float>()),
                                                        Eigen::VectorXf::Zero(nbins));
        fill_sums.reset();
    }

    void SystStruct::SanityCheck() const{
        if(mode == "minmax" && n_univ != 2){
            log<LOG_ERROR>(L"%1% || Systematic variation %2% is tagged as minmax mode, but has %3% universes (can only be 2)") % __func__ % systname.c_str() % n_univ;
            log<LOG_ERROR>(L"Terminating.");
            exit(EXIT_FAILURE);
        }

        log<LOG_DEBUG>(L"%1% || Systematic variation %2% has %3% universes, and is in %4% mode with weight formula: %5%") % __func__ % systname.c_str() % n_univ % mode.c_str() % weight_formula.c_str();
        return;
    }

    void SystStruct::Print() const{
        log<LOG_INFO>(L"%1% || Printing %2%") % __func__ % systname.c_str();
        int i=0;
        for(auto &spec: p_multi_spec){
            log<LOG_INFO>(L"%1% || On Universe %2% for knob %3% ") % __func__ % i % knobval[i];
            spec->Print();
            i++;
        }

        return;
    }


    namespace {
        /// A later MCFile's events and systematic fill sums, read on its own thread. MC-stat and
        /// hist-storage sums are computed from all stored events once every file is merged.
        /// Overlap payloads index this file's own events until the merge offsets them.
        struct FileAccumulator {
            PROpeller prop;
            std::vector<std::vector<SystStruct>> syst;
            OverlapRecords overlap;
        };

        void AppendOverlapRecords(OverlapRecords &dst, const OverlapRecords &src, uint32_t event_offset) {
            dst.keys.insert(dst.keys.end(), src.keys.begin(), src.keys.end());
            dst.channel.insert(dst.channel.end(), src.channel.begin(), src.channel.end());
            dst.common.insert(dst.common.end(), src.common.begin(), src.common.end());
            for(uint32_t p : src.payload) dst.payload.push_back(p + event_offset);
        }

        std::unique_ptr<FileAccumulator> EmptyFileAccumulator(const PROconfig &inconfig, const std::vector<std::vector<SystStruct>> &syst_vector) {
            auto acc = std::make_unique<FileAccumulator>();
            for(size_t i = 0; i < inconfig.m_num_variables; ++i) {
                acc->prop.variable_values.emplace_back();
                acc->prop.variable_bin_indices.emplace_back();
            }
            // The copies share the float spectra, which nobody writes until FinishFill; each
            // gets its own fill sums.
            acc->syst = syst_vector;
            for(auto &sv : acc->syst)
                for(auto &st : sv)
                    if(st.fill_sums) st.StartFill();
            return acc;
        }

        /// Append a later file's events to dst and add its fill sums (called in file order).
        void MergeFileAccumulator(PROpeller &dst, std::vector<std::vector<SystStruct>> &dst_syst, FileAccumulator &src, OverlapRecords &dst_overlap) {
            PROpeller &sp = src.prop;
            const size_t first_event = dst.NEvent();
            AppendOverlapRecords(dst_overlap, src.overlap, (uint32_t)first_event);
            auto append = [](auto &to, const auto &from) { to.insert(to.end(), from.begin(), from.end()); };
            append(dst.added_weights, sp.added_weights);
            append(dst.model_rule, sp.model_rule);
            for(size_t v = 0; v < dst.variable_values.size(); ++v) {
                append(dst.variable_values[v], sp.variable_values[v]);
                append(dst.variable_bin_indices[v], sp.variable_bin_indices[v]);
            }
            if(sp.has_matching_vars) {
                if(dst.matching_var_values.empty()) dst.matching_var_values.resize(sp.matching_var_values.size());
                dst.has_matching_vars = true;
                for(size_t iv = 0; iv < sp.matching_var_values.size(); ++iv) append(dst.matching_var_values[iv], sp.matching_var_values[iv]);
            }
            for(size_t iv = 0; iv < dst_syst.size(); ++iv)
                for(size_t is = 0; is < dst_syst[iv].size(); ++is)
                    dst_syst[iv][is].AddFillSums(src.syst[iv][is]);
        }

        /// MC-stat and pre-binned hist storage from all stored events, summed in double. The
        /// MC-stat entry becomes sqrt of the Kish effective count, sqrt(N_eff) = Σw/sqrt(Σw²);
        /// PROsyst's square().inverse() then gives the exact fractional MC-stat variance
        /// Σw²/(Σw)² for arbitrary event weights (1/N when all weights in a bin are equal).
        void FillEventSums(const PROconfig &inconfig, PROpeller &prop) {
            for(size_t i = 0; i < inconfig.m_num_variables; ++i) {
                PROspecAccumulator sums(prop.variable_mc_stat_err[i].size());
                for(size_t ev = 0; ev < prop.NEvent(); ++ev) {
                    const int bin = prop.variable_bin_indices[i][ev];
                    if(bin >= 0) sums.Fill(bin, prop.added_weights[ev]);
                }
                prop.variable_mc_stat_err[i] = (sums.sumw2.array() > 0).select(sums.sumw.array() / sums.sumw2.array().sqrt(), 0.0).cast<float>().matrix();
            }
            // One pair at a time keeps a single double matrix alive.
            for(size_t i = 0; i < inconfig.m_num_variables; ++i)
                for(size_t j = i + 1; j < inconfig.m_num_variables; ++j) {
                    if(!prop.variable_hist_storage.has(i,j)) continue;
                    Eigen::MatrixXf &h = prop.variable_hist_storage.set(i,j);
                    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(h.rows(), h.cols());
                    for(size_t ev = 0; ev < prop.NEvent(); ++ev) {
                        const int bi = prop.variable_bin_indices[i][ev], bj = prop.variable_bin_indices[j][ev];
                        if(bi >= 0 && bj >= 0) sum(bi, bj) += prop.added_weights[ev];
                    }
                    h = sum.cast<float>();
                }
        }
    }

    int PROcess_CAFAna(const PROconfig &inconfig, std::vector<std::vector<SystStruct>> &syst_vector, PROpeller& inprop,bool noxrootd, size_t nthreads, PROoverlapMC *overlap_out){

        log<LOG_DEBUG>(L"%1% || Loading Monte Carlo Files") % __func__ ;

        int num_files = inconfig.m_num_mcgen_files;

        log<LOG_DEBUG>(L"%1% || Using a total of %2% individual files") % __func__  % num_files;

        std::vector<long int> nentries(num_files,0);
        std::vector<std::unique_ptr<TFile>> files(num_files);
        //std::vector<TTree*> trees(num_files,nullptr);//keep as bare pointers because of ROOT :(
        std::vector<TChain*> chains(num_files,nullptr);
        std::vector<std::vector<TChain*>> friendChains(num_files) ;


        std::vector<std::vector<std::map<std::string, std::vector<eweight_type>*>>> f_event_weights(num_files);
        std::vector<std::vector<std::map<std::string, std::vector<eweight_type>*>>> f_knob_vals(num_files);
        std::map<std::string, int> map_systematic_num_universe;
        std::map<std::string, std::pair<int, int>> map_systematic_universe_source; // sys -> (fid, nuniverse) of the first file carrying it, for cross-file consistency checks
        std::map<std::string, std::vector<eweight_type>> map_systematic_knob_vals;
        std::map<std::string, std::string> map_systematic_type;

        //open files, and link trees and branches
        int good_event = 0;
        bool useXrootD = !noxrootd;

        // Validate apply_to_subchannel wildcards up front: each pattern must match at
        // least one subchannel fullname (unanchored regex, same convention as norm/flat;
        // plain substrings work as-is), and only the weight/universe-based types honor it.
        for(const auto& [sys_name, pattern] : inconfig.m_mcgen_variation_apply_to_subchannel){
            std::regex re = CompilePattern(pattern, "apply_to_subchannel of systematic " + sys_name);
            bool any_match = false;
            for(const auto& fullname : inconfig.m_fullnames){
                if(PatternMatches(fullname, re)){ any_match = true; break; }
            }
            if(!any_match){
                log<LOG_ERROR>(L"%1% || ERROR! apply_to_subchannel='%2%' for systematic %3% matches NO subchannel fullname. Is this a typo?") % __func__ % pattern.c_str() % sys_name.c_str();
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            auto type_it = inconfig.m_mcgen_variation_type_map.find(sys_name);
            const std::string sys_type = (type_it != inconfig.m_mcgen_variation_type_map.end()) ? type_it->second : "";
            // Every type honours the pattern. Weight/universe-based types (and hist1d/2d,
            // explicit_spline, norm) are scoped here at fill time (non-matching events fill
            // all universes at the CV weight, and the weight branch is not read where no
            // subchannel matches); flat, norm_to_covariance, external covariances, mcstat and
            // DetVar systematics are scoped by PROsyst::ApplySubchannelScopes after they are
            // built. For norm/flat the NAME:percent pattern and apply_to_subchannel intersect.
            const std::vector<std::string> per_event_types = {"spline", "spline_to_covariance", "covariance", "covariance_to_spline", "norm", "hist1d", "hist2d", "explicit_spline", "binned_unconstrained", "spline_cross_quad"};
            const bool per_event = std::find(per_event_types.begin(), per_event_types.end(), sys_type) != per_event_types.end();
            log<LOG_INFO>(L"%1% || apply_to_subchannel='%2%' for systematic %3% (type '%4%') will be applied %5%.") % __func__ % pattern.c_str() % sys_name.c_str() % sys_type.c_str()
                % (per_event ? "at fill time and re-asserted after the systematic is built" : "after the systematic is built (PROsyst::ApplySubchannelScopes)");
        }

        // True if any subchannel filled by this MCFile matches the systematic's
        // apply_to_subchannel wildcard (or if the systematic has no wildcard).
        // Files with no matching subchannel are not required (or even asked) to
        // carry the systematic's weight branch.
        auto file_has_matching_subchannel = [&inconfig](int fid, const std::string &sys_name) -> bool {
            auto it = inconfig.m_mcgen_variation_apply_to_subchannel.find(sys_name);
            if(it == inconfig.m_mcgen_variation_apply_to_subchannel.end()) return true;
            std::regex re = CompilePattern(it->second, "apply_to_subchannel of systematic " + sys_name);
            for(const auto &bv : inconfig.m_branch_variables[fid])
                if(PatternMatches(bv->associated_hist, re)) return true;
            return false;
        };


        for(int fid=0; fid < num_files; ++fid) {
            const auto& fn = inconfig.m_mcgen_file_name.at(fid);

            nentries[fid] = buildMCFileChain(inconfig, fid, useXrootD, chains[fid], friendChains[fid]);



            // grab branches 
            int num_branch = inconfig.m_branch_variables[fid].size();
            f_event_weights[fid].resize(1);//was num_branch
            f_knob_vals[fid].resize(1);//was num_brach
            bool gotWeights = false;
            // The weight-branch setup below runs ONCE per file (first branch iteration).
            // It used to consult that first branch's incl_systematics flag for the whole
            // file, so a file whose FIRST <branch> was incl_systematics="false" (cosmics
            // first, beam after) bound no friend-tree weight branches at all and every
            // later systematics-carrying branch died at fill time. Decide per FILE instead.
            bool file_has_syst_branch = false;
            for(const auto &bv: inconfig.m_branch_variables[fid])
                if(bv->GetIncludeSystematics()) { file_has_syst_branch = true; break; }

            for(int ib = 0; ib != num_branch; ++ib) {

                std::shared_ptr<BranchVariable> branch_variable = inconfig.m_branch_variables[fid][ib];

                //quick check that this branch associated subchannel is in the known chanels;
                int is_valid_subchannel = 0;
                for(const auto &name: inconfig.m_fullnames){
                    if(branch_variable->associated_hist==name){
                        log<LOG_DEBUG>(L"%1% || Found a valid subchannel for this branch %2%") % __func__  % name.c_str();
                        ++is_valid_subchannel;
                    }
                }
                if(is_valid_subchannel==0){
                    log<LOG_ERROR>(L"%1% || This branch did not match one defined in the .xml : %2%") % __func__ % inconfig.m_xmlname.c_str();
                    log<LOG_ERROR>(L"%1% || There is probably a typo somehwhere in xml!") % __func__;
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);

                }else if(is_valid_subchannel>1){
                    log<LOG_ERROR>(L"%1% || This branch matched more than 1 subchannel!: %2%") % __func__ %  branch_variable->associated_hist.c_str();
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);
                }

                //branch_variable->branch_formula = std::make_shared<TTreeFormula>(("branch_form_"+std::to_string(fid) +"_" + std::to_string(ib)).c_str(), branch_variable->name.c_str(), chains[fid]);
                //log<LOG_INFO>(L"%1% || Setting up reco variable for this branch: %2%") % __func__ %  branch_variable->name.c_str();
                //branch_variable->branch_true_L_formula = std::make_shared<TTreeFormula>(("branch_L_form_"+std::to_string(fid) +"_" + std::to_string(ib)).c_str(), branch_variable->true_L_name.c_str(), chains[fid]);
                //log<LOG_INFO>(L"%1% || Setting up L variable for this branch: %2%") % __func__ %  branch_variable->true_L_name.c_str();
                //branch_variable->branch_true_value_formula = std::make_shared<TTreeFormula>(("branch_true_form_"+std::to_string(fid) +"_" + std::to_string(ib)).c_str(), branch_variable->true_param_name.c_str(), chains[fid]);
                //log<LOG_INFO>(L"%1% || Setting up true E variable for this branch: %2%") % __func__ %  branch_variable->true_param_name.c_str();
                //branch_variable->branch_true_pdg_formula = std::make_shared<TTreeFormula>(("branch_pdg_form_"+std::to_string(fid) +"_" + std::to_string(ib)).c_str(), branch_variable->pdg_name.c_str(), chains[fid]);
                //log<LOG_INFO>(L"%1% || Setting up PDG variable for this branch: %2%") % __func__ %  branch_variable->pdg_name.c_str();
                //if (branch_variable->hist_reweight) {
                //branch_variable->branch_true_proton_mom_formula = std::make_shared<TTreeFormula>(("branch_pmom_form_"+std::to_string(fid) +"_" + std::to_string(ib)).c_str(), branch_variable->true_proton_mom_name.c_str(), chains[fid]);
                //log<LOG_INFO>(L"%1% || Setting up leading proton momentum variable for this branch: %2%") % __func__ %  branch_variable->true_proton_mom_name.c_str();
                //branch_variable->branch_true_proton_costh_formula = std::make_shared<TTreeFormula>(("branch_costh_form_"+std::to_string(fid) +"_" + std::to_string(ib)).c_str(), branch_variable->true_proton_costh_name.c_str(), chains[fid]);
                //log<LOG_INFO>(L"%1% || Setting up leading proton costh variable for this branch: %2%") % __func__ %  branch_variable->true_proton_costh_name.c_str();
                //}
                int other_count = 0;
                for(const auto &name: branch_variable->variable_names) {
                    log<LOG_INFO>(L"%1% || Setting up variable formula for file %2%, branch %3% (%4%): %5%") % __func__ % fid % ib % branch_variable->associated_hist.c_str() % name.c_str();
                    branch_variable->branch_variable_formulas.push_back(std::make_shared<ROOTFormula>(
                        "branch_variable_form_"+std::to_string(fid) +"_" + std::to_string(ib)+"_"+std::to_string(other_count),
                        name, chains[fid]));
                    other_count++;
                }


                //grab weight formulas (weight_1, weight_2, ...)
                for(int wi = 0; wi < inconfig.m_mcgen_num_weights[fid][ib]; ++wi){
                    const std::string& wname = inconfig.m_mcgen_weight_names[fid][ib][wi];
                    log<LOG_INFO>(L"%1% || Setting up weight_%2% for file %3%, branch %4% (%5%): %6%") % __func__ % (wi+1) % fid % ib % branch_variable->associated_hist.c_str() % wname.c_str();
                    branch_variable->branch_weight_formulas.push_back(std::make_shared<ROOTFormula>(
                        "branch_weight_"+std::to_string(wi+1)+"_"+std::to_string(fid)+"_" + std::to_string(ib),
                        wname, chains[fid]));
                    log<LOG_INFO>(L"%1% || Successfully set up weight_%2% for this branch: %3%") % __func__ % (wi+1) % wname.c_str();
                }


                // check to make sure if its in allowlist, it IS in files
                std::vector<std::string> allowlist_check;

                //grab eventweight branch
                if(!gotWeights){
                    for(const TObject* branch: *chains[fid]->GetListOfBranches()) {
                        log<LOG_DEBUG>(L"%1% || Checking if branch %2% is in allowlist") % __func__ %  branch->GetName();

                        if (std::find(inconfig.m_mcgen_variation_allowlist.begin(), inconfig.m_mcgen_variation_allowlist.end(), branch->GetName()) != inconfig.m_mcgen_variation_allowlist.end()) {
                            if(!file_has_matching_subchannel(fid, branch->GetName())){
                                log<LOG_INFO>(L"%1% || NOT setting up eventweight map for branch %2% in fid %3%: no subchannel in this file matches its apply_to_subchannel wildcard.") % __func__ % branch->GetName() % fid;
                            } else {
                            log<LOG_INFO>(L"%1% || Setting up eventweight map for this branch: %2% for fid %3%") % __func__ %  branch->GetName() % fid;
                            chains[fid]->SetBranchAddress(branch->GetName(), &(f_event_weights[fid][0][branch->GetName()]));
                            allowlist_check.push_back(branch->GetName());
                            }
                        } else if(strlen(branch->GetName()) > 6 && strcmp(branch->GetName() + strlen(branch->GetName()) - 6, "_sigma") == 0) {
                            log<LOG_INFO>(L"%1% || Setting up knob val list using branch %2% for fid %3%") % __func__ % branch->GetName() % fid;
                            chains[fid]->SetBranchAddress(branch->GetName(), &(f_knob_vals[fid][0][branch->GetName()]));
                            allowlist_check.push_back(branch->GetName());
                        }
                    }
                    if(inconfig.m_mcgen_numfriends[fid]>0){
                        log<LOG_DEBUG>(L"%1% || Some Friend Processing") % __func__ ;
                        for(const TObject* friend_: *chains[fid]->GetListOfFriends()) {
                            for(const TObject* branch: *((TFriendElement*)friend_)->GetTree()->GetListOfBranches()) {
                                log<LOG_DEBUG>(L"%1% || Checking if branch %2% is in allowlist") % __func__ %  branch->GetName();

                                if (std::find(inconfig.m_mcgen_variation_allowlist.begin(), inconfig.m_mcgen_variation_allowlist.end(), branch->GetName()) != inconfig.m_mcgen_variation_allowlist.end()) {
                                    if(file_has_syst_branch){
                                        if(!file_has_matching_subchannel(fid, branch->GetName())){
                                            log<LOG_INFO>(L"%1% || NOT setting up eventweight map for friend branch %2% in fid %3%: no subchannel in this file matches its apply_to_subchannel wildcard.") % __func__ % branch->GetName() % fid;
                                        } else {
                                        log<LOG_INFO>(L"%1% || Setting up eventweight map for this branch: %2%") % __func__ %  branch->GetName();

                                        chains[fid]->SetBranchAddress(branch->GetName(), &(f_event_weights[fid][0][branch->GetName()]));
                                        allowlist_check.push_back(branch->GetName());
                                        }


                                    }else{
                                        log<LOG_INFO>(L"%1% || EXPLICITLY NOT Setting up eventweight map for this branch: %2%") % __func__ %  branch->GetName();
                                    }
                                } else if(strlen(branch->GetName()) > 6 && strcmp(branch->GetName() + strlen(branch->GetName()) - 6, "_sigma") == 0) {
                                    log<LOG_INFO>(L"%1% || Setting up knob val list using branch %2%") % __func__ % branch->GetName();
                                    chains[fid]->SetBranchAddress(branch->GetName(), &(f_knob_vals[fid][0][branch->GetName()]));
                                    allowlist_check.push_back(branch->GetName());
                                }
                            }
                        }
                    }
                    gotWeights = true;
                    if(file_has_syst_branch){
                        for(const auto &variation: inconfig.m_mcgen_variation_allowlist){
                            std::string type = inconfig.m_mcgen_variation_type_map.at(variation);
                            if (std::find(allowlist_check.begin(), allowlist_check.end(), variation  ) == allowlist_check.end() && (type=="covariance" || type=="covariance_to_spline" || type=="spline" || type=="spline_to_covariance")) {
                                if(!file_has_matching_subchannel(fid, variation)){
                                    log<LOG_INFO>(L"%1% || Variation %2% not required in FileID %3%: no subchannel in this file matches its apply_to_subchannel wildcard.") % __func__ % variation.c_str() % fid;
                                    continue;
                                }
                                log<LOG_ERROR>(L"%1% || ERROR! You have a variation named %2% in your allowlist, so you definitely want it, but its NOT found in the files. Is this a typo? FileID %3%") % __func__ % variation.c_str() %fid  ;
                                throw std::runtime_error("Allowlist variation not in file.");
                            }
                        }
                    }
                }//


                log<LOG_INFO>(L"%1% || This mcgen file has %2% friends.") % __func__ %  inconfig.m_mcgen_numfriends[fid];

            } //end of branch loop


            //calculate how many universes each systematic has.
            log<LOG_INFO>(L"%1% || Start calculating number of universes for systematics") % __func__;
            chains.at(fid)->GetEntry(good_event);

            for(int ib = 0; ib != num_branch; ++ib) {
                const auto& branch_variable = inconfig.m_branch_variables[fid][ib];
                auto& f_weight = f_event_weights[fid][0];
                auto& f_knob = f_knob_vals[fid][0];

                if(branch_variable->GetIncludeSystematics()){
                    for(const auto& it : f_weight){
                        log<LOG_DEBUG>(L"%1% || On systematic: %2%") % __func__ % it.first.c_str();

                        int count = std::count(inconfig.m_mcgen_variation_allowlist.begin(), inconfig.m_mcgen_variation_allowlist.end(), it.first);
                        if(count==0){
                            log<LOG_DEBUG>(L"%1% || Skip systematic: %2% as its not in the AllowList!!") % __func__ % it.first.c_str();
                            continue;
                        }

                        count = std::count(inconfig.m_mcgen_variation_denylist.begin(), inconfig.m_mcgen_variation_denylist.end(), it.first);
                        if(count>0){
                            log<LOG_DEBUG>(L"%1% || Skip systematic: %2% as it is in the DenyList!!") % __func__ % it.first.c_str();
                            continue;
                        }

                        log<LOG_INFO>(L"%1% || %2% has %3% montecarlo variations in branch %4%") % __func__ % it.first.c_str() % it.second->size() % branch_variable->associated_hist.c_str();

                        // Cross-file consistency: universes from every file sharing a
                        // systematic land in the same SystStruct slots, so the counts must
                        // agree. A zero-size vector here means this file's probe entry
                        // carries no weights for the systematic — skip it rather than
                        // record a misleading count (the fill-time size guard catches any
                        // real per-event shortfall with a named error).
                        int nuniv = (int)it.second->size();
                        if(nuniv == 0) continue;
                        auto prev = map_systematic_universe_source.find(it.first);
                        if(prev != map_systematic_universe_source.end() && prev->second.second != nuniv){
                            log<LOG_ERROR>(L"%1% || Systematic %2% has %3% universes in file %4% (%5%) but %6% in file %7% (%8%). Every MCFile whose subchannels are covered by a systematic must carry the same number of universes for it, or exempt itself via apply_to_subchannel= or incl_systematics=\"false\".") % __func__ % it.first.c_str() % prev->second.second % prev->second.first % inconfig.m_mcgen_file_name[prev->second.first].c_str() % nuniv % fid % inconfig.m_mcgen_file_name[fid].c_str();
                            log<LOG_ERROR>(L"Terminating.");
                            exit(EXIT_FAILURE);
                        }
                        map_systematic_universe_source.emplace(it.first, std::make_pair(fid, nuniv));
                        map_systematic_num_universe[it.first] = nuniv;
                        if(f_knob.find(it.first+"_sigma") != std::end(f_knob)) {
                            const std::vector<eweight_type> &kv = *f_knob[it.first+"_sigma"];
                            auto kprev = map_systematic_knob_vals.find(it.first);
                            if(kprev == map_systematic_knob_vals.end()){
                                map_systematic_knob_vals[it.first] = kv;
                            }else if(kprev->second != kv){
                                // Same count but different sigma grid/order: file B's universes
                                // would land on file A's knot positions — a silently scrambled
                                // spline, the same corruption class as duplicate knobvals.
                                log<LOG_ERROR>(L"%1% || Knob (sigma) values for systematic %2% in file %3% (%4%) differ from an earlier file's. Files sharing a systematic must store identical knob grids, or exempt themselves via apply_to_subchannel= or incl_systematics=\"false\".") % __func__ % it.first.c_str() % fid % inconfig.m_mcgen_file_name[fid].c_str();
                                log<LOG_ERROR>(L"Terminating.");
                                exit(EXIT_FAILURE);
                            }
                        }
                    }
                }
            }
        } // end fid

        //Do we have any flat systeatics?
        if(inconfig.m_num_variation_type_flat>0){
            for(auto& allow_sys : inconfig.m_mcgen_variation_type_map){
                if(allow_sys.second=="flat"){
                    map_systematic_num_universe[allow_sys.first] = -1;
                }
            }
        }

        // binned_unconstrained: the per-bin response is exactly linear in the parameter, so
        // PROsyst synthesizes the splines analytically. No universes, no weight branch.
        if(inconfig.m_num_variation_type_binned_unconstrained>0){
            for(auto& allow_sys : inconfig.m_mcgen_variation_type_map){
                if(allow_sys.second=="binned_unconstrained"){
                    map_systematic_num_universe[allow_sys.first] = 0;
                }
            }
        }

        // Do we have any norm systematics?
        if(inconfig.m_num_variation_type_norm>0 || inconfig.m_num_variation_type_norm_to_covariance>0){
            for(auto& allow_sys : inconfig.m_mcgen_variation_type_map){
                if(allow_sys.second=="norm"){
                    map_systematic_num_universe[allow_sys.first] = 7;
                }else if(allow_sys.second=="norm_to_covariance"){
                    map_systematic_num_universe[allow_sys.first] = 0;
                }
            }
        }

        //Do we have any external systeatics?
        if(inconfig.m_num_variation_type_external_covariance>0 || inconfig.m_num_variation_type_external_covariance_to_spline>0){
            for(auto& allow_sys : inconfig.m_mcgen_variation_type_map){
                if(allow_sys.second=="external_covariance" || allow_sys.second=="external_covariance_to_spline"){
                    map_systematic_num_universe[allow_sys.first] = -1;
                }
            }
        }
        
        //Do we have any external systeatics?
        if(inconfig.m_num_variation_type_hist1d>0 || inconfig.m_num_variation_type_hist2d>0){
            for(auto& allow_sys : inconfig.m_mcgen_variation_type_map){
                if(allow_sys.second=="hist1d" || allow_sys.second=="hist2d"){
                    // A name matching a <HistVarSection> carries as many universes as
                    // it declared <variation> children (asymmetric case); otherwise the
                    // usual single measured universe (symmetric case).
                    auto hv_it = inconfig.m_histvar_knobvals_map.find(allow_sys.first);
                    map_systematic_num_universe[allow_sys.first] =
                        (hv_it != inconfig.m_histvar_knobvals_map.end()) ? hv_it->second.size() : 1;
                }
            }
        }
        
        //Do we have any external systeatics?
        if(inconfig.m_num_variation_type_explicit>0){
            for(auto& allow_sys : inconfig.m_mcgen_variation_type_map){
                if(allow_sys.second=="explicit_spline"){
                    bool override_knobs = inconfig.m_mcgen_variation_knobval_override.find(allow_sys.first) != inconfig.m_mcgen_variation_knobval_override.end();
                    map_systematic_num_universe[allow_sys.first] = override_knobs ? inconfig.m_mcgen_variation_knobval_override.at(allow_sys.first).size() : 7;
                }
            }
        }

        size_t total_num_systematics = map_systematic_num_universe.size();
        log<LOG_INFO>(L"%1% || Found %2% unique variations") % __func__ % total_num_systematics;
        for(auto& sys_pair : map_systematic_num_universe){
            log<LOG_DEBUG>(L"%1% || Variation: %2% --> %3% universes") % __func__ % sys_pair.first.c_str() % sys_pair.second;
        }

        //syst_vector.emplace_back();// One for each variable. "reco" is no longer special
        for(size_t io = 0; io < inconfig.m_num_variables; ++io)
            syst_vector.emplace_back();

        //constuct object for each systematic variation, and grab weight maps
        log<LOG_INFO>(L"%1% || Now start to grab related weightmaps") % __func__;
        for(auto& sys_pair : map_systematic_num_universe){

            const std::string& sys_name = sys_pair.first;
            std::string sys_weight_formula = "1";
            std::string sys_mode = inconfig.m_mcgen_variation_type_map.at(sys_name);
            int binningindex = inconfig.m_mcgen_variation_binning_map.at(sys_name);

            // apply_to_subchannel: resolve the wildcard to the concrete subchannel fullnames once
            auto apply_it = inconfig.m_mcgen_variation_apply_to_subchannel.find(sys_name);
            const bool has_apply_to = apply_it != inconfig.m_mcgen_variation_apply_to_subchannel.end();
            std::vector<std::string> apply_names;
            if(has_apply_to){
                apply_names = MatchNames(inconfig.m_fullnames, apply_it->second, "apply_to_subchannel of systematic " + sys_name);
                log<LOG_INFO>(L"%1% || Systematic %2% has apply_to_subchannel='%3%' which matches subchannels: %4%") % __func__ % sys_name.c_str() % apply_it->second.c_str() % apply_names;
            }

            for (size_t iv = 0; iv < syst_vector.size(); ++iv) {
                auto& sv = syst_vector[iv];
                sv.emplace_back(sys_name, sys_pair.second);

                log<LOG_INFO>(L"%1% || found mode %2% for systematic %3%: ") % __func__ % sys_mode.c_str() % sys_name.c_str();
                if(sys_weight_formula != "1" || sys_mode !=""){
                    sv.back().SetWeightFormula(sys_weight_formula);
                    sv.back().SetMode(sys_mode);
                }
                if(has_apply_to){
                    sv.back().apply_to_subchannel = apply_it->second;
                    sv.back().apply_to_subchannel_names = apply_names;
                    std::vector<int> applybins;
                    for(const auto &name : apply_names){
                        size_t is = inconfig.GetSubchannelIndex(name);
                        size_t ic = inconfig.GetLocalChannelIndexFromGlobalSubchannelIndex(is);
                        size_t start = inconfig.GetGlobalVariableBinStart(is, iv);
                        for(size_t b = 0; b < inconfig.m_channel_variable_bins[ic][iv].NBins(); b++)
                            applybins.push_back((int)(start+b));
                    }
                    log<LOG_DEBUG>(L"%1% || Systematic %2% applies to global bins %3% of variable %4%.") % __func__ % sys_name.c_str() % applybins % iv;
                }
                // Check if scale is set for this systematic
                if(inconfig.m_mcgen_variation_scale.find(sys_name) != inconfig.m_mcgen_variation_scale.end()) {
                    sv.back().scale = inconfig.m_mcgen_variation_scale.at(sys_name);
                    log<LOG_INFO>(L"%1% || Setting scale=%2% for systematic %3%") % __func__ % sv.back().scale % sys_name.c_str();
                }
                // Check if inflate is set for this systematic
                if(inconfig.m_mcgen_variation_inflate.find(sys_name) != inconfig.m_mcgen_variation_inflate.end()) {
                    sv.back().inflate = inconfig.m_mcgen_variation_inflate.at(sys_name);
                    log<LOG_INFO>(L"%1% || Setting inflate=%2% for systematic %3%") % __func__ % sv.back().inflate % sys_name.c_str();
                }
                if(sys_mode == "spline" || sys_mode == "spline_to_covariance" || sys_mode == "explicit_spline" || sys_mode == "spline_cross_quad") {
                    bool override_knobs = inconfig.m_mcgen_variation_knobval_override.find(sys_name) != inconfig.m_mcgen_variation_knobval_override.end();
                    if(!override_knobs && map_systematic_knob_vals.find(sys_name) == map_systematic_knob_vals.end()) {
                        log<LOG_WARNING>(L"%1% || Expected %2% to have knob vals associated with it, but couldn't find any. Will use -3 to +3 as default.") % __func__ % sys_name.c_str();
                        map_systematic_knob_vals[sys_name] = {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
                        if(sys_mode == "explicit_spline" && inconfig.m_mcgen_explicit_weights.at(sys_name).size() != 7) {
                            log<LOG_ERROR>(L"%1% || Expected exactly 7 weights if no knob values are given for explicit_spline type systematic. Found %2%. Aborting.")
                                % __func__ % inconfig.m_mcgen_explicit_weights.at(sys_name).size();
                        }
                    }
                    sv.back().knob_index = override_knobs ? inconfig.m_mcgen_variation_knobval_override.at(sys_name) : map_systematic_knob_vals[sys_name];
                    sv.back().knobval = sv.back().knob_index;
                    std::sort(sv.back().knobval.begin(), sv.back().knobval.end());
                    sv.back().binning = binningindex;
                    // Check if force_0_cv is set for this systematic
                    if(inconfig.m_mcgen_variation_force_0_cv.find(sys_name) != inconfig.m_mcgen_variation_force_0_cv.end()) {
                        sv.back().force_0_cv = inconfig.m_mcgen_variation_force_0_cv.at(sys_name);
                        log<LOG_INFO>(L"%1% || Setting force_0_cv=true for systematic %2%") % __func__ % sys_name.c_str();
                    }
                    // Check if include_only_weights is set for this systematic
                    if(inconfig.m_mcgen_variation_include_only_weights.find(sys_name) != inconfig.m_mcgen_variation_include_only_weights.end()) {
                        sv.back().include_only_weights = inconfig.m_mcgen_variation_include_only_weights.at(sys_name);
                        log<LOG_INFO>(L"%1% || Setting include_only_weights for systematic %2% (%3% entries)") % __func__ % sys_name.c_str() % sv.back().include_only_weights.size();
                    }
                    // Check if restrict is set for this systematic
                    if(inconfig.m_mcgen_variation_restrict.find(sys_name) != inconfig.m_mcgen_variation_restrict.end()) {
                        sv.back().has_restrict = true;
                        sv.back().restrict_lo = inconfig.m_mcgen_variation_restrict.at(sys_name).first;
                        sv.back().restrict_hi = inconfig.m_mcgen_variation_restrict.at(sys_name).second;
                        log<LOG_INFO>(L"%1% || Setting restrict=[%2%, %3%] for systematic %4%") % __func__ % sv.back().restrict_lo % sv.back().restrict_hi % sys_name.c_str();
                    }
                }
                if(sys_mode == "binned_unconstrained"){
                    // Record which global bins (in the systematic's own binning variable) carry a
                    // free normalization; PROsyst groups them by local bin index into one spline
                    // per bin. The fit parameter is scale-1, so restrict = [lo-1, hi-1].
                    sv.back().binning = binningindex;
                    const std::vector<std::string> &free_names = has_apply_to ? apply_names : inconfig.m_fullnames;
                    std::vector<int> freebins;
                    for(const auto &name : free_names){
                        size_t is = inconfig.GetSubchannelIndex(name);
                        size_t ic = inconfig.GetLocalChannelIndexFromGlobalSubchannelIndex(is);
                        size_t start = inconfig.GetGlobalVariableBinStart(is, binningindex);
                        for(size_t b = 0; b < inconfig.m_channel_variable_bins[ic][binningindex].NBins(); b++)
                            freebins.push_back((int)(start+b));
                    }
                    sv.back().norm_bins = freebins;
                    sv.back().norm_value = 1.0f;
                    const auto &range = inconfig.m_mcgen_variation_scale_range.at(sys_name);
                    sv.back().has_restrict = true;
                    sv.back().restrict_lo = range.first - 1.0f;
                    sv.back().restrict_hi = range.second - 1.0f;
                    log<LOG_INFO>(L"%1% || binned_unconstrained systematic %2% frees bins %3% of variable %4% (scale range [%5%, %6%] -> parameter range [%7%, %8%])")
                        % __func__ % sys_name.c_str() % freebins % binningindex % range.first % range.second % sv.back().restrict_lo % sv.back().restrict_hi;
                }
                if(sys_mode == "covariance_to_spline"){
                    sv.back().binning = binningindex;
                    auto it_nk = inconfig.m_mcgen_variation_num_decomp_knobs.find(sys_name);
                    if(it_nk != inconfig.m_mcgen_variation_num_decomp_knobs.end()) {
                        sv.back().num_decomp_knobs = it_nk->second;
                        log<LOG_INFO>(L"%1% || Setting num_decomp_knobs=%2% for systematic %3%") % __func__ % sv.back().num_decomp_knobs % sys_name.c_str();
                    }
                    auto it_rc = inconfig.m_mcgen_variation_include_resid_cov.find(sys_name);
                    if(it_rc != inconfig.m_mcgen_variation_include_resid_cov.end()) {
                        sv.back().include_resid_cov = it_rc->second;
                    }
                    log<LOG_INFO>(L"%1% || Setting include_resid_cov=%2% for systematic %3%") % __func__ % sv.back().include_resid_cov % sys_name.c_str();
                    log<LOG_INFO>(L"%1% || Systematic variation %2% is a match for a covariance_to_spline systematic. Processing as such. ") % __func__ % sys_name.c_str();
                }
                if(sys_mode == "flat"){
                    // binning defaults to -1; without setting it, process_cafana_event's
                    // var_bin_indices[binning] at the "spline_bin" line reads out of bounds
                    // and aborts. external_covariance below sets it for the same reason.
                    sv.back().binning = binningindex;
                    log<LOG_INFO>(L"%1% || Systematic variation %2% is a match for a flat covariance systematic. Processing a such. ") % __func__ % sys_name.c_str();
                }
                if(sys_mode == "external_covariance"){
                    sv.back().external_filename = inconfig.m_mcgen_variation_external_filename_map.at(sys_name);
                    sv.back().binning = binningindex;
                    log<LOG_INFO>(L"%1% || Systematic variation %2% is a match for an externally loaded covariance systematic. Processing a such. ") % __func__ % sys_name.c_str();
                    log<LOG_INFO>(L"%1% || External filename:  %2%, External Matrix :%3% . Use for variable number %4%") % __func__ % sv.back().external_filename.c_str() % sys_name.c_str() % sv.back().binning;
                }
                if(sys_mode == "external_covariance_to_spline"){
                    sv.back().external_filename = inconfig.m_mcgen_variation_external_filename_map.at(sys_name);
                    sv.back().binning = binningindex;
                    auto it_nk = inconfig.m_mcgen_variation_num_decomp_knobs.find(sys_name);
                    if(it_nk != inconfig.m_mcgen_variation_num_decomp_knobs.end()) {
                        sv.back().num_decomp_knobs = it_nk->second;
                        log<LOG_INFO>(L"%1% || Setting num_decomp_knobs=%2% for systematic %3%") % __func__ % sv.back().num_decomp_knobs % sys_name.c_str();
                    }
                    log<LOG_INFO>(L"%1% || Systematic variation %2% is a match for an externally loaded covariance-to-spline systematic. Processing a such. ") % __func__ % sys_name.c_str();
                    log<LOG_INFO>(L"%1% || External filename:  %2%, External Matrix :%3% . Use for variable number %4%") % __func__ % sv.back().external_filename.c_str() % sys_name.c_str() % sv.back().binning;
                }
                if(sys_mode == "hist1d" || sys_mode == "hist2d") {
                    auto hv_it = inconfig.m_histvar_knobvals_map.find(sys_name);
                    if(hv_it != inconfig.m_histvar_knobvals_map.end()) {
                        map_systematic_knob_vals[sys_name].assign(hv_it->second.begin(), hv_it->second.end());
                    } else {
                        map_systematic_knob_vals[sys_name] = {1.0f};
                    }
                    sv.back().knob_index = map_systematic_knob_vals[sys_name];
                    // knob_index stays in declaration order (parallel to the hist1d/hist2d
                    // TH1/TH2 vector filled in the same order in PROconfig), but PROsyst
                    // expects universes stored from smallest to greatest knob value
                    // Without this, a HistVarSection  declaring its +1 variation before
                    // its -1 (or any non-ascending knobval order) would store universes
                    // out of order.
                    sv.back().knobval = sv.back().knob_index;
                    std::sort(sv.back().knobval.begin(), sv.back().knobval.end());
                    sv.back().binning = binningindex;
                    // restrict= widens the single linear parameter beyond its default
                    // [0,1] knob range (the linear segments extrapolate; use with
                    // mirror="false" for a symmetric response about the CV).
                    if(inconfig.m_mcgen_variation_restrict.find(sys_name) != inconfig.m_mcgen_variation_restrict.end()) {
                        sv.back().has_restrict = true;
                        sv.back().restrict_lo = inconfig.m_mcgen_variation_restrict.at(sys_name).first;
                        sv.back().restrict_hi = inconfig.m_mcgen_variation_restrict.at(sys_name).second;
                        log<LOG_INFO>(L"%1% || Setting restrict=[%2%, %3%] for systematic %4%") % __func__ % sv.back().restrict_lo % sv.back().restrict_hi % sys_name.c_str();
                    }
                }
                if(sys_mode == "norm" || sys_mode == "norm_to_covariance") {
                    log<LOG_INFO>(L"%1% || Systematic variation %2% is a match for a normalization systematic. Processing as such. ") % __func__ % sys_name.c_str();
                    // Split on the LAST colon: the percent never contains one, and the
                    // pattern may (regex constructs like (?:...) or [[:alpha:]]).
                    size_t colonPos = sys_name.rfind(':');
                    if (colonPos == std::string::npos) {
                        log<LOG_ERROR>(L"%1% || ERROR, you asked for a norm spline systematic but its not in NAME:percentate format %2%") % __func__  % sys_name.c_str();
                        exit(EXIT_FAILURE);
                    }
                    std::string wild = sys_name.substr(0, colonPos);
                    std::string sflat_percent  = sys_name.substr(colonPos + 1);
                    float flat_percent = std::stof(sflat_percent);
                    std::vector<double> knob_vals;
                    if(sys_mode == "norm"){
                        sv.back().has_restrict = true;
                        sv.back().restrict_hi = 3.0f;
                        // Weight is 1+k*f: stop at the -3 knot, or earlier where the norm hits zero.
                        sv.back().restrict_lo = std::max(-3.0f, -1.0f/flat_percent);
                        log<LOG_INFO>(L"%1% || Setting restrict=[%2%, %3%] for systematic %4%") % __func__ % sv.back().restrict_lo % sv.back().restrict_hi % sys_name.c_str();
                    }
                    map_systematic_knob_vals[sys_name] = {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
                    sv.back().knob_index = map_systematic_knob_vals[sys_name];
                    sv.back().knobval = sv.back().knob_index;
                    std::sort(sv.back().knobval.begin(), sv.back().knobval.end());

                    log<LOG_INFO>(L"%1% || Pattern %2% (and percent %3%) which matches: ") % __func__ % wild.c_str() % flat_percent;
                    // Unanchored regex (plain substrings behave as before); see PROconfig.h.
                    std::vector<std::string> flatnames = MatchNames(inconfig.m_fullnames, wild, "norm systematic '" + sys_name + "'");
                    if(flatnames.empty()) {
                        log<LOG_ERROR>(L"%1% || ERROR: norm systematic '%2%' pattern '%3%' matches NO subchannel fullname. Fullnames are <mode>_<detector>_<channel>_<subchannel>; matching is an unanchored regex (plain substrings work).") % __func__ % sys_name.c_str() % wild.c_str();
                        exit(EXIT_FAILURE);
                    }
                    log<LOG_INFO>(L"%1% || %2% . ") % __func__  % flatnames;

                    std::vector<int> flatbins;
                    for(auto &name: flatnames){
                        size_t is = inconfig.GetSubchannelIndex(name);
                        size_t ic = inconfig.GetLocalChannelIndexFromGlobalSubchannelIndex(is);

                        size_t start = inconfig.GetGlobalVariableBinStart(is,iv);
                        for(size_t b = 0; b < inconfig.m_channel_variable_bins[ic][iv].NBins(); b++) {
                            flatbins.push_back((int)(start+b));
                        }
                    }
                    log<LOG_INFO>(L"%1% || and fills bins  %2%  .") % __func__  %  flatbins;

                    sv.back().norm_bins=flatbins;
                    sv.back().norm_value = flat_percent;
                    sv.back().binning = binningindex;

                }

                for(size_t i = 0 ; i != inconfig.m_mcgen_weightmaps_patterns.size(); ++i){
                    if (inconfig.m_mcgen_weightmaps_uses[i] && PatternMatches(sys_name, CompilePattern(inconfig.m_mcgen_weightmaps_patterns[i], "weightMaps <variation pattern=>"))) {
                        sys_weight_formula = sys_weight_formula + "*(" + inconfig.m_mcgen_weightmaps_formulas[i]+")";
                        sys_mode           = inconfig.m_mcgen_weightmaps_mode[i];


                        log<LOG_INFO>(L"%1% || Systematic variation %2% is a match for pattern %3%") % __func__ % sys_name.c_str() % inconfig.m_mcgen_weightmaps_patterns[i].c_str();
                        log<LOG_INFO>(L"%1% || Corresponding weight is : %2%") % __func__ % inconfig.m_mcgen_weightmaps_formulas[i].c_str();
                        log<LOG_INFO>(L"%1% || Corresponding mode is : %2%") % __func__ % inconfig.m_mcgen_weightmaps_mode[i].c_str();
                    }
                }
            }
        }


        //sanity check 
        for(auto& sv : syst_vector){
            for(auto &s: sv) {
                s.SanityCheck();
                s.SetHash(inconfig.hash);
            }
        }


        //create 2D multi-universe spec.
        // A carried-only variable (e.g. the model's true L/E) never gets a PROsyst, so its copies
        // stay empty: their universes would be most of the storage and none of the use.
        std::vector<size_t> carried_only;
        for(size_t i = 0; i < syst_vector.size(); ++i){
            if(!inconfig.IsFilledVariable(i)) {
                carried_only.push_back(i);
                continue;
            }
            auto &sv = syst_vector[i];
            for(auto &s: sv) {
                if(!s.HasEventSpectra())
                    continue;
                //Get these binnings right
                s.CreateSpecs( (s.mode == "covariance" ) ? inconfig.m_num_variable_bins_total[i] : inconfig.m_num_variable_bins_total[s.binning]);
                // use the binnign from the variable if covariance, otherise use the binning fdefined for the spline
                s.StartFill();
            }
        }
        if(!carried_only.empty() && !syst_vector.empty() && !syst_vector.front().empty())
            log<LOG_INFO>(L"%1% || Systematic spectra are not built for carried-only variable(s) %2% (not fitted, plotted or a systematic binning).")
                % __func__ % carried_only;


        for(size_t i = 0; i < inconfig.m_num_variables; ++i) {
            inprop.variable_mc_stat_err.push_back(Eigen::VectorXf::Constant(inconfig.m_num_variable_bins_total[i], 0));
        }

        // Pre-binned migration matrices, only for the off-diagonal pairs of filled variables
        // (the only ones FillSpectra reads; see PROpeller::variable_hist_storage).
        inprop.variable_hist_storage.init(inconfig.m_num_variables);
        for(size_t i = 0; i < inconfig.m_num_variables; ++i) {
            if(!inconfig.IsFilledVariable(i)) {
                log<LOG_INFO>(L"%1% || Variable %2% is carried along only (not fitted, plotted or a systematic binning): no pre-binned matrices are stored for it.") % __func__ % i;
                continue;
            }
            for(size_t j = i + 1; j < inconfig.m_num_variables; ++j) {
                if(!inconfig.IsFilledVariable(j)) continue;
                log<LOG_DEBUG>(L"%1% || Init Storage hists (i,j): (%2%,%3%) of size (%4%,%5%).") % __func__ % i % j %  inconfig.m_num_variable_bins_total[i] % inconfig.m_num_variable_bins_total[j]; 
                inprop.variable_hist_storage.set(i,j)= Eigen::MatrixXf::Constant(inconfig.m_num_variable_bins_total[i],inconfig.m_num_variable_bins_total[j],0.0);
            }
        }

        // setup variable storage
        for(size_t i = 0; i < inconfig.m_num_variables; ++i) {
            inprop.variable_values.push_back({});
            inprop.variable_bin_indices.push_back({});
        }

        for(size_t i = 0; i < inconfig.m_num_variables; ++i) {

            inprop.variable_midbin.emplace_back(Eigen::VectorXf::Constant(inconfig.m_num_variable_bins_total[i], 0));
            size_t LE_bin = 0;
            for(size_t im = 0; im < inconfig.m_num_modes; im++){
                for(size_t id =0; id < inconfig.m_num_detectors; id++){
                    for(size_t ic = 0; ic < inconfig.m_num_channels; ic++){
                        std::vector<float> edges = inconfig.m_channel_variable_bins.at(ic)[i].Edges(); // TODO: handle N-dim?
                        for(size_t sc = 0; sc < inconfig.m_num_subchannels.at(ic); sc++){
                            for(size_t j = 0; j < edges.size() - 1; ++j){
                                inprop.variable_midbin.back()(LE_bin++) = (edges[j+1] + edges[j])/2;
                            }
                        }
                    }
                }
            }
        }

        time_t start_time = time(nullptr);
        // Statistical-overlap keys (PROoverlap.h): one record per entry filled from a flagged file.
        // Each file records into its own set (payload = its own event index); the sets are
        // appended in file order at the merge with the file's event offset, as a serial read.
        OverlapRecords overlap_records;
        overlap_records.channels_per_block = inconfig.m_num_channels;
        const bool record_overlap = overlap_out && inconfig.HasOverlapMatching();
        if(record_overlap) {
            for(int fid = 0; fid < num_files; ++fid) {
                const size_t arity = inconfig.m_mcgen_overlap_matching_vars[fid].size();
                if(arity == 0) continue;
                if(overlap_records.arity == 0) overlap_records.arity = arity;
                if(arity != overlap_records.arity) {
                    log<LOG_ERROR>(L"%1% || ERROR: overlap_matching_vars of MCFile %2% has %3% expressions, other MCFiles have %4%.") % __func__ % inconfig.m_mcgen_file_name.at(fid).c_str() % arity % overlap_records.arity;
                    throw std::invalid_argument("overlap_matching_vars arity mismatch");
                }
            }
        }
        OverlapRecords file0_overlap;   // file 0 fills inprop directly; its records are merged first

        log<LOG_INFO>(L"%1% || Start reading the files..") % __func__;

        // MC files are read on up to nthreads threads. File 0 fills inprop and syst_vector
        // directly; each later file fills its own accumulator, merged in file order once every
        // file before it is done. The result does not depend on the thread count, and a
        // single-file config is exactly a serial read.
        std::vector<std::unique_ptr<FileAccumulator>> finished(num_files);
        std::vector<char> file_done(num_files, 0);
        std::mutex merge_mutex;
        int next_merge = 0;
        auto read_file = [&](size_t file_index) {
            const int fid = (int)file_index;
            time_t time_stamp = time(nullptr);
            std::unique_ptr<FileAccumulator> acc = fid == 0 ? nullptr : EmptyFileAccumulator(inconfig, syst_vector);
            PROpeller &fprop = acc ? acc->prop : inprop;
            std::vector<std::vector<SystStruct>> &fsyst = acc ? acc->syst : syst_vector;
            OverlapRecords &foverlap = acc ? acc->overlap : file0_overlap;
            foverlap.arity = overlap_records.arity;
            foverlap.channels_per_block = overlap_records.channels_per_block;
            const auto& fn = inconfig.m_mcgen_file_name.at(fid);
            long int nevents = std::min(inconfig.m_mcgen_maxevents[fid], (long int)(nentries[fid] * inconfig.m_mcgen_partial_load_frac[fid]));
            log<LOG_DEBUG>(L"%1% || Start @files: %2% which has %3% total events, loading fraction %4% (%5% events)") % __func__ % fn.c_str() % nentries[fid] % inconfig.m_mcgen_partial_load_frac[fid] % nevents;
            if(inconfig.m_mcgen_partial_load_frac[fid] != 1.0)
                log<LOG_INFO>(L"%1% || File %2% -- loading %3%%% of events (%4% / %5%)") % __func__ % fid % (inconfig.m_mcgen_partial_load_frac[fid] * 100) % nevents % nentries[fid];

            const bool overlap_file = record_overlap && !inconfig.m_mcgen_overlap_matching_vars[fid].empty();
            std::unique_ptr<OverlapKeyReader> overlap_key, overlap_common;
            std::vector<double> overlap_key_val;
            if(overlap_file) {
                overlap_key = std::make_unique<OverlapKeyReader>("overlapKey_" + std::to_string(fid), inconfig.m_mcgen_overlap_matching_vars[fid], chains[fid]);
                if(!inconfig.m_mcgen_overlap_common[fid].empty())
                    overlap_common = std::make_unique<OverlapKeyReader>("overlapCommon_" + std::to_string(fid), std::vector<std::string>{inconfig.m_mcgen_overlap_common[fid]}, chains[fid]);
                overlap_key_val.resize(overlap_records.arity);
                log<LOG_INFO>(L"%1% || File %2% records statistical-overlap keys (%3% expressions%4%).") % __func__ % fid % overlap_records.arity
                    % (overlap_common ? ", common sample: " + inconfig.m_mcgen_overlap_common[fid] : std::string(", every entry common")).c_str();
            }


            // set up systematic weight formula
            std::vector<float> sys_weight_value(total_num_systematics, 1.0);
            std::vector<std::unique_ptr<TTreeFormula>> sys_weight_formula;
            for(const auto& sv : fsyst){
                for(const auto &s: sv) {
                    if(s.HasWeightFormula())
                        sys_weight_formula.push_back(std::make_unique<TTreeFormula>(("weightMapsFormulas_"+std::to_string(fid)+"_"+ s.GetSysName()).c_str(), s.GetWeightFormula().c_str(),chains[fid]));
                    else
                        sys_weight_formula.push_back(nullptr);
                }
            }
            log<LOG_DEBUG>(L"%1% || Finished setting up systematic weight formula") % __func__;

            // Set up matching variable formulas (used for DetVar CV/variation event alignment)
            const bool has_matching_vars = !inconfig.m_detvar_matching_vars.empty();
            std::vector<std::unique_ptr<TTreeFormula>> matching_var_formulas;
            if(has_matching_vars) {
                if(fprop.matching_var_values.empty()) {
                    fprop.matching_var_values.resize(inconfig.m_detvar_matching_vars.size());
                    fprop.has_matching_vars = true;
                }
                for(size_t iv = 0; iv < inconfig.m_detvar_matching_vars.size(); ++iv) {
                    const std::string& vname = inconfig.m_detvar_matching_vars[iv];
                    matching_var_formulas.push_back(std::make_unique<TTreeFormula>(
                        ("matchingVar_" + std::to_string(fid) + "_" + vname).c_str(),
                        vname.c_str(), chains[fid]));
                    log<LOG_INFO>(L"%1% || Set up matching var formula '%2%' for file %3%") % __func__ % vname.c_str() % fid;
                }
            }

            // grab the subchannel index
            int num_branch = inconfig.m_branch_variables[fid].size();
            auto& branches = inconfig.m_branch_variables[fid];
            std::vector<int> subchannel_index(num_branch, 0);
            log<LOG_DEBUG>(L"%1% || This file includes %2% branch/subchannels") % __func__ % num_branch;
            for(int ib = 0; ib != num_branch; ++ib) {

                const std::string& subchannel_name = inconfig.m_branch_variables[fid][ib]->associated_hist;
                subchannel_index[ib] = inconfig.GetSubchannelIndex(subchannel_name);
                log<LOG_DEBUG>(L"%1% || Subchannel: %2% maps to index: %3%") % __func__ % subchannel_name.c_str() % subchannel_index[ib];
            }

            // apply_to_subchannel: per-branch mask over systematics (1 = the systematic
            // varies events from this branch's subchannel; 0 = fill universes at CV).
            std::vector<std::vector<char>> branch_syst_applies(num_branch, std::vector<char>(total_num_systematics, 1));
            for(size_t is = 0; is < total_num_systematics; ++is){
                const std::string &pattern = fsyst[0][is].apply_to_subchannel;
                if(pattern.empty()) continue;
                std::regex re = CompilePattern(pattern, "apply_to_subchannel of systematic " + fsyst[0][is].GetSysName());
                for(int ib = 0; ib != num_branch; ++ib){
                    if(!PatternMatches(branches[ib]->associated_hist, re)){
                        branch_syst_applies[ib][is] = 0;
                        log<LOG_DEBUG>(L"%1% || Systematic %2% will NOT vary subchannel %3% (apply_to_subchannel='%4%').") % __func__ % fsyst[0][is].GetSysName().c_str() % branches[ib]->associated_hist.c_str() % pattern.c_str();
                    }
                }
            }

            // Systematics dilution for shared subchannels: a branch with
            // incl_systematics="false" whose subchannel is ALSO filled by a
            // systematics-carrying branch (in any MCFile) must still enter every
            // SystStruct CV and universe at its CV weight. Otherwise the fractional
            // response — built from the carrying file's events alone — is scaled by
            // the full summed prediction at chi^2 time, overestimating the systematic
            // by (total/carrying) in every shared bin. Routing such a branch through
            // the fill with an all-zero applies mask reuses the apply_to_subchannel
            // non-matching path (CV-weight fill, no weight branches read), which
            // dilutes exactly. A subchannel with no systematics-carrying claimant
            // keeps the historic skip, so single-source configs are unchanged.
            const std::vector<char> zero_syst_applies(total_num_systematics, 0);
            std::vector<char> branch_force_cv_fill(num_branch, 0);
            for(int ib = 0; ib != num_branch; ++ib){
                if(branches[ib]->GetIncludeSystematics()) continue;
                bool shared_with_syst_branch = false;
                for(const auto& file_branches : inconfig.m_branch_variables)
                    for(const auto& other : file_branches)
                        if(other->GetIncludeSystematics() && other->associated_hist == branches[ib]->associated_hist)
                            shared_with_syst_branch = true;
                if(shared_with_syst_branch){
                    branch_force_cv_fill[ib] = 1;
                    log<LOG_INFO>(L"%1% || Subchannel %2% mixes incl_systematics=\"false\" and systematics-carrying branches: this branch's events fill all universes at CV weight so the shared fractional systematics are correctly diluted.") % __func__ % branches[ib]->associated_hist.c_str();
                }
            }


            // Prune unused branches: disable everything, then re-enable only what our
            // formulas and eventweight maps actually need.  This prevents loading large
            // unused friend-tree columns on each GetEntry.
            //
            // NOTE: We extract branch names from the formula expression strings directly
            // rather than via TTreeFormula::GetNcodes()/GetLeaf(), because the TTreeFormula
            // objects created in the first file-setup loop may have stale internal state
            // (ROOT can close/remap files when processing multiple TChains, invalidating
            // leaf pointers stored inside those objects).
            {
                std::set<std::string> needed;

                // Extract branch-name tokens from all formula expression strings.
                // Uses ROOTFormula::ExtractExprTokens (the canonical skip-list lives there)
                // rather than probing TTreeFormula objects, which may have stale internal
                // state from ROOT closing/remapping files across multiple TChains.
                log<LOG_DEBUG>(L"%1% || Branch pruning fid=%2%: extracting tokens from formula strings") % __func__ % fid;
                for(int ib = 0; ib < num_branch; ib++) {
                    for(const auto& expr : branches[ib]->variable_names)
                        ROOTFormula::ExtractExprTokens(expr, needed);
                    for(const auto& wname : inconfig.m_mcgen_weight_names[fid][ib])
                        ROOTFormula::ExtractExprTokens(wname, needed);
                }
                for(const auto& sv : fsyst)
                    for(const auto& s : sv)
                        if(s.HasWeightFormula())
                            ROOTFormula::ExtractExprTokens(s.GetWeightFormula(), needed);
                for(const auto& vname : inconfig.m_detvar_matching_vars)
                    ROOTFormula::ExtractExprTokens(vname, needed);
                if(overlap_file) {
                    for(const auto& expr : inconfig.m_mcgen_overlap_matching_vars[fid])
                        ROOTFormula::ExtractExprTokens(expr, needed);
                    ROOTFormula::ExtractExprTokens(inconfig.m_mcgen_overlap_common[fid], needed);
                }

                // Branches bound via SetBranchAddress (eventweight maps)
                for(const auto& [name, _] : f_event_weights[fid][0]) needed.insert(name);
                for(const auto& [name, _] : f_knob_vals[fid][0])     needed.insert(name);

                log<LOG_DEBUG>(L"%1% || Branch pruning fid=%2%: needed set has %3% entries, calling SetBranchStatus(*,0)") % __func__ % fid % needed.size();
                chains[fid]->SetBranchStatus("*", 0);
                for(const auto& name : needed) {
                    UInt_t found = 0;
                    chains[fid]->SetBranchStatus(name.c_str(), 1, &found);
                }
                log<LOG_INFO>(L"%1% || Branch pruning fid=%2%: keeping %3% branches") % __func__ % fid % needed.size();
            }

            const std::vector<SystFillPlan> fill_plan = BuildSystFillPlan(inconfig, fsyst, f_event_weights[fid][0]);

            chains[fid]->SetCacheSize(100000000); // 100 MB read-ahead cache
            chains[fid]->AddBranchToCache("*", kTRUE); // cache all active branches

            // Lazy loading of the systematic weight branches. The entry loop below only
            // positions the chain (LoadTree); every TTreeFormula loads the branches it
            // needs by itself at evaluation time
            std::vector<std::string> lazy_weight_names;
            for(const auto& [name, _] : f_event_weights[fid][0]) lazy_weight_names.push_back(name);
            std::vector<TBranch*> lazy_weight_branches;
            long int n_entries_filled = 0, n_entries_weights_loaded = 0;
            std::vector<char> branch_fills(num_branch, 0);
            std::vector<std::vector<float>> branch_weight_vals(num_branch);

            // loop over all entries
            size_t to_print = nevents > 5 ? nevents / 5 : 1;
            if(to_print>50000)to_print=50000;
            int currentTreeNumber = -1;
            bool file_name_logged = false;

            for(long int i=0; i < nevents; ++i) {
                if(i%to_print==0){
                    time_t time_passed = time(nullptr) - time_stamp;
                    if(!file_name_logged){
                        log<LOG_INFO>(L"%1% || File %2% (%6%) -- uni : %3% / %4%  took %5% seconds") % __func__ % fid % i % nevents % time_passed % fn.c_str();
                        file_name_logged = true;
                    }
                    else {
                        log<LOG_INFO>(L"%1% || File %2% -- uni : %3% / %4%  took %5% seconds") % __func__ % fid % i % nevents % time_passed;
                    }
                    time_stamp = time(nullptr);
                }
                // Instead of loading every branch for every entry, we position the chain
                // on entry i and reads nothing, then the formulas load what they need
                // when evaluated
                if(chains[fid]->LoadTree(i) < 0){
                    log<LOG_ERROR>(L"%1% || ERROR: could not load entry %2% of file %3% (%4%).") % __func__ % i % fid % fn.c_str();
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);
                }

                // update the branches to the current event
                for(int ib = 0; ib != num_branch; ++ib) {
                    for(auto &wf: branches[ib]->branch_weight_formulas) {
                        wf->LoadEvent(i);
                    }
                    for(auto &b: branches[ib]->branch_variable_formulas) {
                        b->LoadEvent(i);
                    }
                }

                // Refresh the systematics loaders
                if (chains[fid]->GetTreeNumber() != currentTreeNumber) {
                    currentTreeNumber = chains[fid]->GetTreeNumber();

                    // The TBranch objects belong to the current tree of the chain, so the
                    // lazily loaded weight branches must be looked up again on every switch
                    lazy_weight_branches.clear();
                    for(const auto &name : lazy_weight_names){
                        TBranch *wb = chains[fid]->GetBranch(name.c_str());
                        if(!wb){
                            log<LOG_ERROR>(L"%1% || ERROR: systematic weight branch %2% not found in tree %3% of file %4% (%5%).") % __func__ % name.c_str() % currentTreeNumber % fid % fn.c_str();
                            log<LOG_ERROR>(L"Terminating.");
                            exit(EXIT_FAILURE);
                        }
                        lazy_weight_branches.push_back(wb);
                    }

                   for(size_t is = 0; is != total_num_systematics; ++is){
                        if(fsyst[0][is].HasWeightFormula()){
                            sys_weight_formula[is]->UpdateFormulaLeaves();
                            sys_weight_formula[is]->GetNdata();
                        }
                    }//end sys
                    for(auto& mf : matching_var_formulas) {
                        mf->UpdateFormulaLeaves();
                        mf->GetNdata();
                    }
                    TObjArray* tbranches = chains[fid]->GetListOfBranches();
                    for (int i = 0; i < tbranches->GetEntries(); i++) {
                        TBranch* branch = (TBranch*)tbranches->At(i);
                        const char* branchName = branch->GetName();
                        bool isActive = chains[fid]->GetBranchStatus(branchName);
                        log<LOG_DEBUG>(L"%1% || BRANCH %2% is %3%") % __func__ % branchName % (isActive ? "active" : "inactive");
                    }
                }

                // Which branches fill this entry? process_cafana_event drops an entry whose
                // total weight is exactly zero before storing anything, so such branches
                // are skipped here, before any variable, matching var or universe weight
                // is evaluated. The weights are evaluated once and handed to it.
                bool any_fill = false, need_syst_weights = false;
                for(int ib = 0; ib != num_branch; ++ib) {
                    std::vector<float> &wv = branch_weight_vals[ib];
                    wv.resize(branches[ib]->NumWeights());
                    float total_weight = 1.0;
                    for(size_t wi = 0; wi < wv.size(); ++wi) {
                        wv[wi] = branches[ib]->GetWeight((int)wi);
                        total_weight *= wv[wi];
                    }
                    branch_fills[ib] = (total_weight != 0);
                    if(branch_fills[ib]){
                        any_fill = true;
                        if(branches[ib]->GetIncludeSystematics()) need_syst_weights = true;
                    }
                }
                if(!any_fill) continue;
                ++n_entries_filled;

                if(need_syst_weights){
                    ++n_entries_weights_loaded;
                    for(TBranch *wb : lazy_weight_branches) {
                        wb->GetEntry(wb->GetTree()->GetReadEntry());
                    }
                }

                // grab additional weight for systematics
                for(size_t is = 0; is != total_num_systematics; ++is){
                    if(fsyst[0][is].HasWeightFormula()){
                        sys_weight_value[is] = sys_weight_formula[is]->EvalInstance();
                    }
                }

                // Evaluate matching var values once per TTree entry (same for all branches)
                std::vector<float> current_matching_vals;
                if(has_matching_vars) {
                    for(auto& mf : matching_var_formulas)
                        current_matching_vals.push_back(mf->EvalInstance());
                }
                bool overlap_is_common = true;
                if(overlap_file) {
                    overlap_key->Eval(overlap_key_val.data());
                    if(overlap_common) {
                        double c = 0;
                        overlap_common->Eval(&c);
                        overlap_is_common = (c != 0);
                    }
                }

                //branch loop
                for(int ib = 0; ib != num_branch; ++ib) {
                    if(!branch_fills[ib]) continue;
                    const size_t prop_size_before = fprop.NEvent();
                    process_cafana_event(inconfig, branches[ib], branch_weight_vals[ib], fill_plan, inconfig.m_mcgen_pot[fid]  / inconfig.m_mcgen_scale[fid] * inconfig.m_mcgen_partial_load_frac[fid], subchannel_index[ib], fsyst, sys_weight_value, branch_force_cv_fill[ib] ? zero_syst_applies : branch_syst_applies[ib], fprop, (bool)branch_force_cv_fill[ib]);
                    // Store matching vars only if process_cafana_event actually added an entry
                    // (it skips zero-weight events without pushing to added_weights).
                    if(has_matching_vars && fprop.NEvent() > prop_size_before) {
                        for(size_t iv = 0; iv < current_matching_vals.size(); ++iv)
                            fprop.matching_var_values[iv].push_back(current_matching_vals[iv]);
                    }
                    if(overlap_file && fprop.NEvent() > prop_size_before)
                        foverlap.add(overlap_key_val.data(), OverlapChannelOfSubchannel(inconfig, subchannel_index[ib]),
                                     (uint32_t)prop_size_before, overlap_is_common);
                }

            } //end of entry loop
            log<LOG_INFO>(L"%1% || File %2% -- %3% of %4% entries filled a subchannel; systematic weight branches (%5%) were read for %6% of them.") % __func__ % fid % n_entries_filled % nevents % lazy_weight_names.size() % n_entries_weights_loaded;


            std::lock_guard<std::mutex> lock(merge_mutex);
            finished[fid] = std::move(acc);
            file_done[fid] = 1;
            for(; next_merge < num_files && file_done[next_merge]; ++next_merge) {
                if(!finished[next_merge]) {   // file 0 went straight into inprop
                    AppendOverlapRecords(overlap_records, file0_overlap, 0);
                    continue;
                }
                MergeFileAccumulator(inprop, syst_vector, *finished[next_merge], overlap_records);
                finished[next_merge].reset();
            }
        };
        const size_t file_threads = std::max<size_t>(1, std::min(nthreads, (size_t)std::max(num_files, 1)));
        if(file_threads > 1) log<LOG_INFO>(L"%1% || Reading %2% MC files on %3% threads") % __func__ % num_files % file_threads;
        parallel_for((size_t)num_files, file_threads, read_file);

        //ensure hash is correctly assigned
        inprop.hash=inconfig.hash;
        inprop.SetBlockLayout(inconfig);
        if(record_overlap)
            *overlap_out = BuildOverlapMC(overlap_records, inprop.NEvent(), inconfig.hash);
        FillEventSums(inconfig, inprop);
        for(auto &sv : syst_vector)
            for(auto &s : sv) s.FinishFill();


        time_t time_took = time(nullptr) - start_time;
        log<LOG_INFO>(L"%1% || Finish reading files, it took %2% seconds..") % __func__ % time_took;
        log<LOG_INFO>(L"%1% || DONE") %__func__ ;

        // Cleanup TChain objects to avoid ROOT/Cling JIT crash during global cleanup
        log<LOG_DEBUG>(L"%1% || Cleaning up TChain objects...") % __func__;
        for(int fid = 0; fid < num_files; ++fid) {
            // Delete friend chains first (they were added to main chain)
            for(auto* friendChain : friendChains[fid]) {
                if(friendChain) {
                    delete friendChain;
                }
            }
            friendChains[fid].clear();
            
            // Delete main chain
            if(chains[fid]) {
                delete chains[fid];
                chains[fid] = nullptr;
            }
        }
        log<LOG_DEBUG>(L"%1% || TChain cleanup complete.") % __func__;

        return 0;
    }

    std::vector<PROdata> CreatePROdata(const PROconfig& inconfig){
        log<LOG_INFO>(L"%1% || Start generating data spectrum") % __func__ ;

        int num_files = inconfig.m_num_mcgen_files;
        log<LOG_DEBUG>(L"%1% || Starting to read file and build spectrum!") % __func__ ;
        log<LOG_DEBUG>(L"%1% || Using a total of %2% individual files") % __func__  % num_files;

        std::vector<long int> nentries(num_files,0);
        std::vector<std::vector<float>> pot_scale(num_files); // per (file, branch): the detector follows each branch's subchannel
        std::vector<TChain*> chains(num_files, nullptr);
        std::vector<std::vector<TChain*>> friendChains(num_files);

        for(int fid=0; fid < num_files; ++fid) {
            const auto& fn = inconfig.m_mcgen_file_name.at(fid);

            // No xrootd conversion here, matching the pre-refactor data path.
            nentries[fid] = buildMCFileChain(inconfig, fid, /*useXrootD=*/false, chains[fid], friendChains[fid]);

            // grab branches
            int num_branch = inconfig.m_branch_variables[fid].size();
            pot_scale[fid].assign(num_branch, 1.0f);
            for(int ib = 0; ib != num_branch; ++ib) {

                std::shared_ptr<BranchVariable> branch_variable = inconfig.m_branch_variables[fid][ib];

                //calculate POT scale factor                  
                const std::string& subchannel_name = inconfig.m_branch_variables[fid][ib]->associated_hist;
                int subchannel_index = inconfig.GetSubchannelIndex(subchannel_name);
                int channel_group = subchannel_index / std::accumulate(inconfig.m_num_subchannels.begin(), inconfig.m_num_subchannels.end(), 0);
                int det = channel_group % inconfig.m_num_detectors;

                float spec_pot = inconfig.m_det_pot[det];
                //log<LOG_INFO>(L"%1% || Spectrum will be generated with %2% POT") % __func__ % spec_pot;
                
                float ps = 1.0f;
                if(inconfig.m_mcgen_pot.at(fid) != -1){
                    ps = spec_pot/inconfig.m_mcgen_pot.at(fid);
                }
                ps *= inconfig.m_mcgen_scale[fid];
                ps /= inconfig.m_mcgen_partial_load_frac[fid];
                pot_scale[fid][ib] = ps;
                log<LOG_INFO>(L"%1% || Branch POT: %2%, additional scale: %3%") % __func__ %  inconfig.m_mcgen_pot.at(fid) % inconfig.m_mcgen_scale[fid];
                log<LOG_INFO>(L"%1% || POT scale factor: %2%") % __func__ %  pot_scale[fid][ib];


                //quick check that this branch associated subchannel is in the known chanels;
                int is_valid_subchannel = 0;
                for(const auto &name: inconfig.m_fullnames){
                    if(branch_variable->associated_hist==name){
                        log<LOG_DEBUG>(L"%1% || Found a valid subchannel for this branch %2%") % __func__  % name.c_str();
                        ++is_valid_subchannel;
                    }
                }
                if(is_valid_subchannel==0){
                    log<LOG_ERROR>(L"%1% || This branch did not match one defined in the .xml : %2%") % __func__ % inconfig.m_xmlname.c_str();
                    log<LOG_ERROR>(L"%1% || There is probably a typo somehwhere in xml!") % __func__;
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);

                }else if(is_valid_subchannel>1){
                    log<LOG_ERROR>(L"%1% || This branch matched more than 1 subchannel!: %2%") % __func__ %  branch_variable->associated_hist.c_str();
                    log<LOG_ERROR>(L"Terminating.");
                    exit(EXIT_FAILURE);
                }


                int other_count = 0;
                for(const auto &name: branch_variable->variable_names) {
                    branch_variable->branch_variable_formulas.push_back(std::make_shared<ROOTFormula>(
                        "branch_variabler_form_"+std::to_string(fid) +"_" + std::to_string(ib)+"_"+std::to_string(other_count),
                        name, chains[fid]));
                    other_count++;
                }

                //grab weight formulas (weight_1, weight_2, ...)
                for(int wi = 0; wi < inconfig.m_mcgen_num_weights[fid][ib]; ++wi){
                    const std::string& wname = inconfig.m_mcgen_weight_names[fid][ib][wi];
                    log<LOG_INFO>(L"%1% || Setting up weight_%2% for this branch: %3%") % __func__ % (wi+1) % wname.c_str();
                    branch_variable->branch_weight_formulas.push_back(std::make_shared<ROOTFormula>(
                        "branch_weight_"+std::to_string(wi+1)+"_"+std::to_string(fid)+"_" + std::to_string(ib),
                        wname, chains[fid]));
                }

            } //end of branch loop
        } // end fid

        time_t start_time = time(nullptr);
        std::vector<PROspecAccumulator> data_sums;
        for(size_t io = 0; io < inconfig.m_num_variables; ++io)
            data_sums.emplace_back(inconfig.m_num_variable_bins_total[io], /*with_errors=*/false);

        // Statistical overlap (PROoverlap.h): a record per filled entry of a flagged file,
        // with that entry's bin in every variable.
        const bool record_overlap = inconfig.HasOverlapMatching();
        OverlapRecords overlap_records;
        overlap_records.channels_per_block = inconfig.m_num_channels;
        std::vector<std::vector<int>> overlap_record_bins;

        log<LOG_INFO>(L"%1% || Start reading the files..") % __func__;
        for(int fid=0; fid < num_files; ++fid) {
            const auto& fn = inconfig.m_mcgen_file_name.at(fid);
            long int nevents = std::min(inconfig.m_mcgen_maxevents[fid], (long int)(nentries[fid] * inconfig.m_mcgen_partial_load_frac[fid]));
            log<LOG_DEBUG>(L"%1% || Start @files: %2% which has %3% total events, loading fraction %4% (%5% events)") % __func__ % fn.c_str() % nentries[fid] % inconfig.m_mcgen_partial_load_frac[fid] % nevents;
            if(inconfig.m_mcgen_partial_load_frac[fid] != 1.0)
                log<LOG_INFO>(L"%1% || File %2% -- loading %3%%% of events (%4% / %5%)") % __func__ % fid % (inconfig.m_mcgen_partial_load_frac[fid] * 100) % nevents % nentries[fid];

            // grab the subchannel index
            int num_branch = inconfig.m_branch_variables[fid].size();
            auto& branches = inconfig.m_branch_variables[fid];
            std::vector<std::string> branch_fullname;
            branch_fullname.reserve(num_branch);
            log<LOG_INFO>(L"%1% || This file includes %2% branch/channels") % __func__ % num_branch;
            for(int ib = 0; ib != num_branch; ++ib) {
                const std::string& hist_name = inconfig.m_branch_variables[fid][ib]->associated_hist;
                branch_fullname.push_back(hist_name);
            }

            const bool overlap_file = record_overlap && !inconfig.m_mcgen_overlap_matching_vars[fid].empty();
            if(overlap_file && !inconfig.m_mcgen_overlap_common[fid].empty()) {
                log<LOG_ERROR>(L"%1% || ERROR: overlap_common is for MC MCFiles only (data overlap is the events actually shared); remove it from data MCFile %2%.") % __func__ % fn.c_str();
                throw std::invalid_argument("overlap_common on a data MCFile");
            }
            std::unique_ptr<OverlapKeyReader> overlap_key;
            std::vector<double> overlap_key_val;
            if(overlap_file) {
                overlap_key = std::make_unique<OverlapKeyReader>("dataOverlapKey_" + std::to_string(fid), inconfig.m_mcgen_overlap_matching_vars[fid], chains[fid]);
                if(overlap_records.arity == 0) overlap_records.arity = overlap_key->Arity();
                if(overlap_key->Arity() != overlap_records.arity) {
                    log<LOG_ERROR>(L"%1% || ERROR: overlap_matching_vars of data MCFile %2% has %3% expressions, other data MCFiles have %4%.") % __func__ % fn.c_str() % overlap_key->Arity() % overlap_records.arity;
                    throw std::invalid_argument("overlap_matching_vars arity mismatch");
                }
                overlap_key_val.resize(overlap_records.arity);
                log<LOG_INFO>(L"%1% || Data file %2% records statistical-overlap keys (%3% expressions).") % __func__ % fid % overlap_records.arity;
            }

            // Prune unused branches: disable everything, then re-enable only what our
            // formulas actually need.
            //
            // NOTE: extract tokens from formula strings directly rather than via
            // TTreeFormula::GetNcodes()/GetLeaf(), because TTreeFormula objects created
            // during the first fid loop may have stale internal state (ROOT can
            // close/remap files when processing multiple TChains, invalidating leaf
            // pointers stored inside those objects).
            {
                std::set<std::string> needed;
                log<LOG_DEBUG>(L"%1% || Branch pruning fid=%2%: extracting tokens from formula strings") % __func__ % fid;
                for(int ib = 0; ib < num_branch; ib++) {
                    for(const auto& expr : branches[ib]->variable_names)
                        ROOTFormula::ExtractExprTokens(expr, needed);
                    for(const auto& wname : inconfig.m_mcgen_weight_names[fid][ib])
                        ROOTFormula::ExtractExprTokens(wname, needed);
                }
                if(overlap_file)
                    for(const auto& expr : inconfig.m_mcgen_overlap_matching_vars[fid])
                        ROOTFormula::ExtractExprTokens(expr, needed);
                log<LOG_DEBUG>(L"%1% || Branch pruning fid=%2%: needed set has %3% entries, calling SetBranchStatus(*,0)") % __func__ % fid % needed.size();
                chains[fid]->SetBranchStatus("*", 0);
                for(const auto& name : needed) {
                    UInt_t found = 0;
                    chains[fid]->SetBranchStatus(name.c_str(), 1, &found);
                }
                log<LOG_INFO>(L"%1% || Branch pruning fid=%2%: keeping %3% branches") % __func__ % fid % needed.size();
            }

            chains[fid]->SetCacheSize(100000000); // 100 MB read-ahead cache
            chains[fid]->AddBranchToCache("*", kTRUE); // cache all active branches

            // loop over all entries
            for(long int i=0; i < nevents; ++i) {
                if(i%1000==0)	log<LOG_INFO>(L"%1% || -- uni : %2% / %3%") % __func__ % i % nevents;
                chains[fid]->GetEntry(i);

                // update the formulas to the current event (handles TChain file transitions)
                for(int ib = 0; ib != num_branch; ++ib) {
                    for(auto &wf: branches[ib]->branch_weight_formulas) {
                        wf->LoadEvent(i);
                    }
                    for(auto &b: branches[ib]->branch_variable_formulas) {
                        b->LoadEvent(i);
                    }
                }
                if(overlap_file) overlap_key->Eval(overlap_key_val.data());

                //branch loop
                for(int ib = 0; ib != num_branch; ++ib) {
                    std::vector<BranchVariable::Value> vars = branches[ib]->GetVariables();
                    float additional_weight = branches[ib]->GetTotalWeight();
                    additional_weight *= pot_scale[fid][ib];

                    if(additional_weight == 0) //skip on event failing cuts
                        continue;

                    std::vector<int> var_bin_indices;
                    for(size_t i = 0; i < vars.size(); ++i) {
                        var_bin_indices.push_back(FindGlobalVariableBin(inconfig, vars[i], branch_fullname[ib], i));
                    }


                    for(size_t io = 0; io < inconfig.m_num_variables; ++io)
                        if(var_bin_indices[io] >= 0)
                            data_sums[io].Fill(var_bin_indices[io], additional_weight);

                    if(overlap_file) {
                        if(std::fabs(additional_weight - 1.0f) > 1e-4f) {
                            log<LOG_ERROR>(L"%1% || ERROR: data MCFile %2% carries overlap_matching_vars but entry %3% (%4%) has weight %5%. Overlap counting needs unit-weight data events.")
                                % __func__ % fn.c_str() % i % branch_fullname[ib].c_str() % additional_weight;
                            throw std::runtime_error("overlap on weighted data");
                        }
                        overlap_records.add(overlap_key_val.data(), OverlapChannelOfSubchannel(inconfig, inconfig.GetSubchannelIndex(branch_fullname[ib])),
                                            (uint32_t)overlap_record_bins.size());
                        overlap_record_bins.push_back(var_bin_indices);
                    }
                }  //end of branch loop
            } //end of entry loop
        } //end of file loop
        time_t time_took = time(nullptr) - start_time;
        log<LOG_INFO>(L"%1% || Generating data spectrum took %2% seconds..") % __func__ % time_took;

        // Cleanup TChain objects
        for(int fid = 0; fid < num_files; ++fid) {
            for(auto* friendChain : friendChains[fid]) {
                delete friendChain;
            }
            if(chains[fid]) {
                delete chains[fid];
                chains[fid] = nullptr;
            }
        }

        // "Data" from these files is often weighted MC (POT-scaled fake data):
        // its statistical error is Poisson sqrt(N) of the bin content, not
        // sqrt(sum w^2). Identical for unit-weight data.
        std::vector<PROdata> data;
        for(const auto &sums : data_sums) {
            const Eigen::VectorXf content = sums.sumw.cast<float>();
            const Eigen::VectorXf poisson_err = content.array().max(0.0f).sqrt();
            data.emplace_back(content, poisson_err);
        }

        if(record_overlap) {
            const auto groups = overlap_records.Join("data");
            for(size_t io = 0; io < inconfig.m_num_variables; ++io) {
                std::map<std::vector<int>, size_t> cell_index;
                OverlapCells &cells = data[io].overlap;
                for(const auto &g : groups) {
                    std::vector<int> bins;
                    for(size_t r : g) {
                        const int b = overlap_record_bins[overlap_records.payload[r]][io];
                        if(b >= 0) bins.push_back(b);
                    }
                    std::sort(bins.begin(), bins.end());
                    if(bins.size() < 2) continue;
                    auto [it, inserted] = cell_index.emplace(bins, cells.size());
                    if(inserted) {
                        cells.bins.push_back(bins);
                        cells.count.push_back(0.0f);
                    }
                    cells.count[it->second] += 1.0f;
                }
                data[io].has_overlap = true;
            }
            log<LOG_INFO>(L"%1% || Data overlap: %2% flagged data entries, %3% shared events. Variable %4%: %5%")
                % __func__ % overlap_records.size() % groups.size() % inconfig.i_prime % DescribeOverlap(data[inconfig.i_prime]).c_str();
        }

        return data;
    }


    std::vector<SystFillPlan> BuildSystFillPlan(const PROconfig &inconfig, std::vector<std::vector<SystStruct>> &syst_vector, const std::map<std::string, std::vector<eweight_type>*> &eventweight_map){
        using Mode = SystFillPlan::Mode;
        std::vector<SystFillPlan> plan(syst_vector.empty() ? 0 : syst_vector[0].size());
        for(size_t i = 0; i < plan.size(); ++i){
            SystFillPlan &p = plan[i];
            for(auto &sv : syst_vector) p.per_var.push_back(&sv[i]);
            for(size_t io = 0; io < p.per_var.size(); ++io)
                if(p.per_var[io]->fill_sums) {
                    p.fill_vars.push_back(io);
                    p.fill.push_back(p.per_var[io]);
                }
            const SystStruct &s0 = *p.per_var.front();
            const std::string &m = s0.mode;
            if(m == "spline" || m == "spline_to_covariance" || m == "spline_cross_quad") p.mode = Mode::Spline;
            else if(m == "covariance")           p.mode = Mode::Covariance;
            else if(m == "covariance_to_spline") p.mode = Mode::CovToSpline;
            else if(m == "norm")                 p.mode = Mode::Norm;
            else if(m == "hist1d")               p.mode = Mode::Hist1d;
            else if(m == "hist2d")               p.mode = Mode::Hist2d;
            else if(m == "explicit_spline")      p.mode = Mode::Explicit;
            p.needs_weights = (p.mode == Mode::Spline || p.mode == Mode::Covariance || p.mode == Mode::CovToSpline);
            auto it = eventweight_map.find(s0.GetSysName());
            if(it != eventweight_map.end()) p.weights = &it->second;

            // Universes are stored smallest-to-greatest knob value: universe is goes to the
            // slot of knob_index[is] in the sorted knobval (knobval.size() if absent).
            if(p.mode == Mode::Spline || p.mode == Mode::Hist1d || p.mode == Mode::Hist2d || p.mode == Mode::Explicit){
                p.slot.resize(std::max(0, s0.GetNUniverse()));
                for(size_t is = 0; is < p.slot.size(); ++is){
                    size_t u = s0.knobval.size();
                    if(is < s0.knob_index.size()) {
                        for(u = 0; u < s0.knobval.size(); ++u)
                            if(s0.knobval[u] == s0.knob_index[is]) break;
                    }
                    p.slot[is] = u;
                }
            }
            if(p.mode == Mode::Norm){
                for(size_t io = 0; io < p.per_var.size(); ++io){
                    std::vector<char> mask(inconfig.m_num_variable_bins_total[io], 0);
                    for(int b : p.per_var[io]->norm_bins)
                        if(b >= 0 && b < (int)mask.size()) mask[b] = 1;
                    p.norm_bin.push_back(std::move(mask));
                }
            }
            if(p.mode == Mode::Explicit) p.explicit_weights = &inconfig.m_mcgen_explicit_weights.at(s0.systname);
            if(p.mode == Mode::Hist1d || p.mode == Mode::Hist2d){
                p.hist_axes = &inconfig.m_mcgen_variation_histaxisvars_map.at(s0.systname);
                if(p.mode == Mode::Hist1d) p.hist1d = &inconfig.m_mcgen_variation_hist1d_map.at(s0.systname);
                else                       p.hist2d = &inconfig.m_mcgen_variation_hist2d_map.at(s0.systname);
                auto hv = inconfig.m_histvar_subchannels_map.find(s0.systname);
                if(hv != inconfig.m_histvar_subchannels_map.end()) p.hist_subchannels = &hv->second;
            }
        }
        return plan;
    }

    void process_cafana_event(const PROconfig &inconfig, const std::shared_ptr<BranchVariable>& branch, const std::vector<float>& weight_vals, const std::vector<SystFillPlan>& plan, float mcpot, int subchannel_index, std::vector<std::vector<SystStruct>> &syst_vector, const std::vector<float>& syst_additional_weight, const std::vector<char>& syst_applies, PROpeller& inprop, bool force_syst_cv_fill){
        using Mode = SystFillPlan::Mode;
        // Reused across events (thread_local: DetVar files are processed on several threads).
        thread_local std::vector<BranchVariable::Value> vars;
        thread_local std::vector<int> var_bin_indices;

        int total_num_sys = syst_vector[0].size();
        int run_syst = branch->GetIncludeSystematics() || force_syst_cv_fill;

        // Weights first: a branch whose cut fails (zero weight) adds nothing, so its variables
        // and bins are never needed. The product runs in the same order as GetTotalWeight.
        int num_weights = (int)weight_vals.size();
        float total_weight = 1.0;
        for(int wi = 0; wi < num_weights; ++wi) total_weight *= weight_vals[wi];

        int channel_group = subchannel_index / std::accumulate(inconfig.m_num_subchannels.begin(), inconfig.m_num_subchannels.end(), 0);
        int det = channel_group % inconfig.m_num_detectors;

        float pot_scale = inconfig.m_det_pot[det] / mcpot;
        float mc_weight = total_weight * pot_scale;

        if(mc_weight == 0)
            return;

        int model_rule = branch->GetModelRule();

        branch->GetVariablesInto(vars);
        var_bin_indices.resize(vars.size());
        for(size_t i = 0; i < vars.size(); ++i)
            var_bin_indices[i] = FindGlobalVariableBin(inconfig, vars[i], subchannel_index, i);

        inprop.added_weights.push_back(mc_weight);
        inprop.model_rule.push_back((int)model_rule);

        // Save the variables
        for (unsigned i_var = 0; i_var < inprop.NVariable(); i_var++) {
            inprop.variable_bin_indices[i_var].push_back(var_bin_indices[i_var]);
            inprop.variable_values[i_var].push_back(vars[i_var].first());
        }

        // MC-stat and hist-storage sums are taken from the stored events once all files are read
        // (FillEventSums).

        if(!run_syst) return;

        for(int i = 0; i != total_num_sys; ++i){
            const SystFillPlan &p = plan[i];
            // Only the filled variables' structs; metadata (mode, universes, binning) from variable 0's.
            const std::vector<SystStruct*> &var_syst_objs = p.fill;
            const SystStruct *front = p.per_var.front();

            float additional_weight = syst_additional_weight.at(i); // extra per-systematic weights, unrelated to the per-event additional_weight set in the xml file
            // apply_to_subchannel: 0 means this systematic does not vary this branch's
            // subchannel (fill all universes at the CV weight below).
            const bool applies = syst_applies.empty() || syst_applies[i];
            // The spline/covariance/covariance_to_spline paths below read this file's weight
            // vector; a missing weight name (branch typo, absent friend tree) must fail loudly
            // here. Non-applying systematics never read it, and their weight branch may
            // legitimately be absent from this file.
            if(p.needs_weights && applies && p.weights == nullptr){
                log<LOG_ERROR>(L"%1% || ERROR: systematic '%2%' (mode %3%) has no entry in the event weight map. "
                               L"Check that the variation name matches a weight branch in the input files.")
                    % __func__ % front->GetSysName().c_str() % front->mode.c_str();
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            const std::vector<eweight_type> *weights = (p.needs_weights && applies) ? *p.weights : nullptr;
            // Per-event universe-count guard: the setup-time check reads one probe
            // entry per MCFile, which cannot see mixed universe counts inside a
            // TChain wildcard or per-event variation. Fail here with names instead
            // of reading past the end of the weight vector below.
            if(weights && (int)weights->size() < front->GetNUniverse()){
                log<LOG_ERROR>(L"%1% || ERROR: systematic '%2%' has only %3% universe weights in the current event but %4% are expected. "
                               L"Mixed universe counts across the files of one <MCFile> (TChain wildcard/filelist)?")
                    % __func__ % front->GetSysName().c_str() % weights->size() % front->GetNUniverse();
                log<LOG_ERROR>(L"Terminating.");
                exit(EXIT_FAILURE);
            }
            const int spline_bin = (p.mode == Mode::Covariance || p.mode == Mode::None) ? -1 : var_bin_indices[front->binning];

            if(!applies){
                // Fill every universe at the CV weight: the resulting splines are exactly
                // flat at 1 and the covariance deviation is exactly zero in this
                // subchannel's bins, so PROsyst and everything downstream see "no
                // systematic here" without any special casing.
                if(p.mode == Mode::Covariance){
                    for(size_t k = 0; k < p.fill_vars.size(); ++k) {
                        const int b = var_bin_indices[p.fill_vars[k]];
                        if(b >= 0){
                            var_syst_objs[k]->FillCV(b, mc_weight);
                            for(int iuni = 0; iuni < front->GetNUniverse(); ++iuni)
                                var_syst_objs[k]->FillUniverse(iuni, b, mc_weight);
                        }
                    }
                } else if(p.mode != Mode::None){
                    if(spline_bin >= 0){
                        for(auto so: var_syst_objs){
                            so->FillCV(spline_bin, mc_weight);
                            for(int iuni = 0; iuni < so->GetNUniverse(); ++iuni)
                                so->FillUniverse(iuni, spline_bin, mc_weight);
                        }
                    }
                }
                // flat/external_covariance modes have no per-event spectra to fill.
                continue;
            }

            if(p.mode == Mode::Spline) {
                if(spline_bin < 0) continue;
                for(auto so: var_syst_objs)
                    so->FillCV(spline_bin, mc_weight);

                for(int is = 0; is < front->GetNUniverse(); ++is){
                    const size_t u = p.slot[is];
                    float w = static_cast<float>((*weights)[is]);
                    if(std::isnan(w) || std::isinf(w)) {
                        log<LOG_WARNING>(L"%1% || Encountered a bad weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % w % front->GetSysName().c_str();
                        w = 1;
                    } else if(w > 30) {
                        log<LOG_WARNING>(L"%1% || Encountered a very large weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % w % front->GetSysName().c_str();
                        w = 1;
                    }
                    for(auto so: var_syst_objs){
                        if (!so->include_only_weights.empty()) {
                            // Compute weight using only the included weights (avoids divide-by-zero)
                            float included_weight = 1.0;
                            for(int idx : so->include_only_weights) {
                                int wi = idx - 1; // convert 1-based to 0-based
                                if(wi >= 0 && wi < num_weights) {
                                    included_weight *= weight_vals[wi];
                                }
                            }
                            so->FillUniverse(u, spline_bin, included_weight * pot_scale * additional_weight * w);
                        } else {
                            so->FillUniverse(u, spline_bin, mc_weight * additional_weight * w);
                        }
                    }
                }

                continue;

            }else if(p.mode == Mode::Covariance){

                for(size_t k = 0; k < p.fill_vars.size(); ++k) {
                    const int b = var_bin_indices[p.fill_vars[k]];
                    if(b >= 0) var_syst_objs[k]->FillCV(b, mc_weight);
                }
                for(int iuni = 0; iuni < front->GetNUniverse(); ++iuni){
                    float raw_weight = static_cast<float>((*weights)[iuni]);
                    // Same non-finite guard the spline path applies at its w:
                    // one NaN/inf universe weight would silently NaN the whole
                    // covariance (later zeroed by toFiniteMatrix, hiding the
                    // bad input). Warn so the input problem is visible.
                    if(std::isnan(raw_weight) || std::isinf(raw_weight)){
                        log<LOG_WARNING>(L"%1% || Non-finite universe weight %2% for covariance systematic '%3%' universe %4%; using 1.")
                            % __func__ % raw_weight % front->GetSysName().c_str() % iuni;
                        raw_weight = 1;
                    }
                    float scaled_weight = raw_weight * front->scale; // apply scale factor (default 1.0)
                    float sys_wei = run_syst ? additional_weight * scaled_weight :  1.0;
                    if(std::isnan(sys_wei) || std::isinf(sys_wei)) {
                        log<LOG_WARNING>(L"%1% || Encountered a bad weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % sys_wei % front->GetSysName().c_str();
                        sys_wei = 1;
                    } else if(sys_wei > 30) {
                        log<LOG_WARNING>(L"%1% || Encountered a very large weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % sys_wei % front->GetSysName().c_str();
                        sys_wei = 1;
                    }
                    for(size_t k = 0; k < p.fill_vars.size(); ++k) {
                        const int b = var_bin_indices[p.fill_vars[k]];
                        if(b >= 0) var_syst_objs[k]->FillUniverse(iuni, b, mc_weight * sys_wei);
                    }
                }
            }else if(p.mode == Mode::CovToSpline){
                if(spline_bin < 0) continue;
                for(auto so: var_syst_objs)
                    so->FillCV(spline_bin, mc_weight);
                for(int iuni = 0; iuni < front->GetNUniverse(); ++iuni){
                    float raw_weight = static_cast<float>((*weights)[iuni]);
                    if(std::isnan(raw_weight) || std::isinf(raw_weight)){
                        log<LOG_WARNING>(L"%1% || Non-finite universe weight %2% for covariance_to_spline systematic '%3%' universe %4%; using 1.")
                            % __func__ % raw_weight % front->GetSysName().c_str() % iuni;
                        raw_weight = 1;
                    }
                    float scaled_weight = raw_weight * front->scale;
                    float sys_wei = run_syst ? additional_weight * scaled_weight : 1.0;
                    if(std::isnan(sys_wei) || std::isinf(sys_wei)) {
                        log<LOG_WARNING>(L"%1% || Encountered a bad weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % sys_wei % front->GetSysName().c_str();
                        sys_wei = 1;
                    } else if(sys_wei > 30) {
                        log<LOG_WARNING>(L"%1% || Encountered a very large weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % sys_wei % front->GetSysName().c_str();
                        sys_wei = 1;
                    }
                    for(auto so: var_syst_objs){
                        so->FillUniverse(iuni, spline_bin, mc_weight * sys_wei);
                    }
                }
                continue;
            } else if(p.mode == Mode::Norm) {
                if(spline_bin < 0) continue;
                for(auto so: var_syst_objs)
                    so->FillCV(spline_bin, mc_weight);

                for(int is = 0; is < front->GetNUniverse(); ++is){
                    for(size_t k = 0; k < p.fill_vars.size(); ++k){
                        SystStruct *so = var_syst_objs[k];
                        const size_t ivar = p.fill_vars[k];
                        // Each variable's SystStruct carries norm_bins in ITS OWN bin
                        // space, so the event's bin must be tested per variable.
                        float norm_shift_percentage = 0.0;
                        const int b = var_bin_indices[ivar];
                        if(b >= 0 && b < (int)p.norm_bin[ivar].size() && p.norm_bin[ivar][b]){
                            norm_shift_percentage =  so->norm_value;
                       }
                       so->FillUniverse(is, spline_bin, mc_weight * additional_weight * (1+so->knobval[is]*norm_shift_percentage) );
                    }
                }
                continue;
            } else if(p.mode == Mode::Hist1d) {
                if(spline_bin < 0) continue;
                int var_num = (*p.hist_axes)[0];
                float val = vars[var_num].first();
                const auto &hists = *p.hist1d;

                for(auto so: var_syst_objs) so->FillCV(spline_bin, mc_weight);

                // A HistVarSection may optionally restrict which subchannels this
                // systematic's ratio-histogram lookup applies to (mirrors DetVarSection's
                // <subchannel> list). Events outside that restriction get an inert
                // (weight=1) fill below rather than skipping the loop
                bool in_scope = true;
                if(p.hist_subchannels && !p.hist_subchannels->empty()) {
                    in_scope = p.hist_subchannels->count(inconfig.GetSubchannelName(subchannel_index)) > 0;
                }

                // One measured universe (symmetric, hists.size()==1) or several
                // (asymmetric, via HistVarSection), filled into the sorted-knob slot (p.slot).
                for(int is = 0; is < front->GetNUniverse(); ++is) {
                    const size_t u = p.slot[is];

                    float wgt = 1;
                    if(in_scope) {
                        TH1 *h = hists[is];
                        int bin = h->FindBin(val);
                        wgt = h->GetBinContent(bin);
                        if(std::isnan(val) || std::isinf(val)) wgt = 1;
                        if(val < h->GetXaxis()->GetXmin() || val > h->GetXaxis()->GetXmax()) wgt = 1;
                    }

                    for(auto so: var_syst_objs)
                        so->FillUniverse(u, spline_bin, wgt*mc_weight);
                }

            } else if(p.mode == Mode::Hist2d) {
                if(spline_bin < 0) continue;
                int xvar_num = (*p.hist_axes)[0];
                int yvar_num = (*p.hist_axes)[1];
                float xval = vars[xvar_num].first();
                float yval = vars[yvar_num].first();
                const auto &hists = *p.hist2d;

                for(auto so: var_syst_objs) so->FillCV(spline_bin, mc_weight);

                // See the hist1d branch above for the rationale.
                bool in_scope = true;
                if(p.hist_subchannels && !p.hist_subchannels->empty()) {
                    in_scope = p.hist_subchannels->count(inconfig.GetSubchannelName(subchannel_index)) > 0;
                }

                for(int is = 0; is < front->GetNUniverse(); ++is) {
                    const size_t u = p.slot[is];

                    float wgt = 1;
                    if(in_scope) {
                        TH2 *h = hists[is];
                        int bin = h->FindBin(xval, yval);
                        wgt = h->GetBinContent(bin);
                        if(std::isnan(xval) || std::isnan(yval) || std::isinf(xval) || std::isinf(yval)) wgt = 1;
                        if(xval < h->GetXaxis()->GetXmin() || xval > h->GetXaxis()->GetXmax()
                            || yval < h->GetYaxis()->GetXmin() || yval > h->GetYaxis()->GetXmax()) wgt = 1;
                    }

                    for(auto so: var_syst_objs)
                        so->FillUniverse(u, spline_bin, wgt*mc_weight);
                }
            } else if(p.mode == Mode::Explicit) {
                if(spline_bin < 0) continue;
                for(auto so: var_syst_objs)
                    so->FillCV(spline_bin, mc_weight);

                for(int is = 0; is < front->GetNUniverse(); ++is){
                    const size_t u = p.slot[is];

                    float w = (*p.explicit_weights)[is];
                    if(std::isnan(w) || std::isinf(w)) {
                        log<LOG_WARNING>(L"%1% || Encountered a bad weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % w % front->systname.c_str();
                        w = 1;
                    } else if(w > 30) {
                        log<LOG_WARNING>(L"%1% || Encountered a very large weight (%2%) for syst %3%. Setting to 1 instead.")
                            % __func__ % w % front->systname.c_str();
                        w = 1;
                    }
                    for(auto so: var_syst_objs){
                        if (!so->include_only_weights.empty()) {
                            // Compute weight using only the included weights (avoids divide-by-zero)
                            float included_weight = 1.0;
                            for(int idx : so->include_only_weights) {
                                int wi = idx - 1; // convert 1-based to 0-based
                                if(wi >= 0 && wi < num_weights) {
                                    included_weight *= weight_vals[wi];
                                }
                            }
                            so->FillUniverse(u, spline_bin, included_weight * pot_scale * additional_weight * w);
                        } else {
                            so->FillUniverse(u, spline_bin, mc_weight * additional_weight * w);
                        }
                    }
                }
            }
        }

    }



}//namespace

