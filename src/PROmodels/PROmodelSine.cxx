/**
 * @file PROmodelSine.cxx
 * @brief Recipe-driven sine-kernel oscillation models: shared kernel + the recipe registry.
 * @author PROfit Collaboration
 *
 * @details The recipes below that replace former concrete classes (numudis, nueapp,
 * nuedis, 3+1, 3+1_angles, 3+1_3A/3B/3C) copy the legacy amplitude/derivative
 * expression blocks VERBATIM — including mixed float/double sub-expressions and the
 * exact association order — so the recipe models reproduce the old get_probs and
 * get_probs_grad output bit-for-bit. Do not "clean up" those expressions; see the
 * GradStyle/SineJacs documentation in PROmodelSine.h.
 */
#include "PROmodels/PROmodelSine.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace PROfit {

// ------------------------------------------------------------------
// PROsineModel kernel
// ------------------------------------------------------------------

PROsineModel::PROsineModel(const PROpeller &prop, const std::map<std::string,int> &parameter_map,
                           const SineModelRecipe &recipe, const std::map<std::string,double> &options)
    : recipe_(recipe)
{
    for(const auto &[name, def] : recipe.options) {
        auto it = options.find(name);
        option_vals_.push_back(it == options.end() ? def : (float)it->second);
    }
    for(const auto &kv : options) {
        bool known = false;
        for(const auto &o : recipe.options) known = known || kv.first == o.first;
        if(!known) {
            log<LOG_ERROR>(L"%1% || <model> option %2% is not accepted by model %3%. Terminating.")
                % __func__ % kv.first.c_str() % recipe.tag;
            throw std::runtime_error("Unknown <model> option for sine-kernel model");
        }
    }
    J_ = recipe.channels.size();
    if(J_ == 0 || J_ > kMaxSineChannels) {
        log<LOG_ERROR>(L"%1% || Recipe %2% has %3% channels; must be 1..%4%. Terminating.")
            % __func__ % recipe.tag % J_ % kMaxSineChannels;
        throw std::runtime_error("SineModelRecipe channel count out of range");
    }
    for(size_t c = 0; c < J_; ++c) {
        forms_[c] = recipe.channels[c].form;
        if(recipe.channels[c].form != ProbForm::Null)
            osc_channels_.push_back((uint8_t)c);
        model_functions.push_back([this, c](const Eigen::VectorXf &v, float le) {
            return this->channel_prob(c, v, le);
        });
        prob_types.push_back(c);
    }

    if(parameter_map.find("L/E") == parameter_map.end()) {
        log<LOG_ERROR>(L"%1%, %2% || Missing expected parameter: 'L/E'. Make sure its in your model section of XML.") % __func__ % __LINE__;
        throw std::runtime_error("Missing parameter: L/E");
    }
    ivars = {parameter_map.at("L/E")};

    if(recipe.constraint)
        model_constraint = [this](const Eigen::VectorXf &v) { return recipe_.constraint(*this, v); };

    build_hists_and_combined(prop);

    nparams = recipe.params.size();
    if(nparams == 0 || nparams > kMaxSineParams) {
        log<LOG_ERROR>(L"%1% || Recipe %2% has %3% params; must be 1..%4%. Terminating.")
            % __func__ % recipe.tag % nparams % kMaxSineParams;
        throw std::runtime_error("SineModelRecipe parameter count out of range");
    }
    lb = Eigen::VectorXf(nparams);
    ub = Eigen::VectorXf(nparams);
    default_val = Eigen::VectorXf(nparams);
    for(size_t i = 0; i < nparams; ++i) {
        const SineParameterSpec &p = recipe.params[i];
        param_names.push_back(p.name);
        pretty_param_names.push_back(p.pretty);
        pretty_param_units.push_back(p.unit);
        is_log10.push_back(p.log10);
        lb((Eigen::Index)i) = p.lb;
        ub((Eigen::Index)i) = p.ub;
        default_val((Eigen::Index)i) = p.def;
        // The pin-by-equal-bounds idiom (FC/AFC/bkg-only seeds) requires the
        // default to lie inside the box.
        if(!(p.def >= p.lb && p.def <= p.ub)) {
            log<LOG_ERROR>(L"%1% || Recipe %2% param %3% default %4% outside [%5%, %6%]. Terminating.")
                % __func__ % recipe.tag % p.name % p.def % p.lb % p.ub;
            throw std::runtime_error("SineModelRecipe default outside bounds");
        }
    }
    build_param_index();
    if(recipe.setup) recipe.setup(*this);

    log<LOG_INFO>(L"%1% || setting up sine-kernel model %2% with %3% params and %4% channels.")
        % __func__ % recipe.tag % nparams % J_;
    for(size_t i = 0; i < nparams; i++) {
        log<LOG_INFO>(L"%1% || Param %2% is %3% with lower bound/upper bound of %4%/%5% and default %6%")
            % __func__ % i % param_names[i].c_str() % lb[i] % ub[i] % default_val[i];
    }
}

float PROsineModel::channel_prob(size_t c, const Eigen::VectorXf &phys, float le) const {
    // Per-event scalar path backing model_functions; used only by the base-class
    // FD fallback and pybind, never by the built binary's hot path (get_probs and
    // get_probs_grad are overridden below).
    SineAmps amp;
    recipe_.amps(*this, phys, amp);
    if(forms_[c] == ProbForm::Null) return 1.0f;
    float sinterm = std::sin(1.266932679f * amp.dmsq * le);
    return forms_[c] == ProbForm::Appearance ? amp.A[c] * sinterm * sinterm
                                             : 1.0f - amp.A[c] * sinterm * sinterm;
}

float PROsineModel::cell_sin2(float freq, float le, float hw, float *ds2_dfreq) {
    // <sin^2 x> = (1 - cos 2x sinc u)/2 over a uniform window of half-width hw in L/E
    // (u = 2 freq hw), in double: x is large at high dmsq.
    const double x2 = 2.0 * (double)freq * le;
    double dS;
    const double S = osc_sinc(2.0 * (double)freq * hw, ds2_dfreq ? &dS : nullptr);
    if(ds2_dfreq) *ds2_dfreq = (float)(le * std::sin(x2) * S - std::cos(x2) * hw * dS);
    return (float)(0.5 * (1.0 - std::cos(x2) * S));
}

Eigen::MatrixXf PROsineModel::get_probs(const Eigen::VectorXf &phys, const std::vector<std::vector<float>> &var_arrs) const {
    const auto &le_arr = var_arrs[0];

    // Amplitudes once per call; per grid point only sin + one multiply-add per channel.
    SineAmps amp;
    recipe_.amps(*this, phys, amp);
    const float freq = 1.266932679f * amp.dmsq;

    // Column-major (Eigen default) is REQUIRED: probs.data() is consumed flattened
    // as [col0|col1|...] against H_combined (see FillSpectra, src/PROcess.cxx).
    Eigen::MatrixXf probs(le_arr.size(), J_);

    // Underflow/overflow cells of the binned grid (hw > 0) are averaged over their spread.
    const std::vector<float> *hw = &var_arrs == &phys_grid ? &phys_axes_hw[0] : nullptr;

    for(size_t i = 0; i < le_arr.size(); ++i) {
        if(hw && (*hw)[i] > 0) {
            const float s2 = cell_sin2(freq, le_arr[i], (*hw)[i], nullptr);
            for(size_t c = 0; c < J_; ++c)
                probs(i, c) = forms_[c] == ProbForm::Null ? 1.0f
                            : forms_[c] == ProbForm::Appearance ? amp.A[c] * s2 : 1.0f - amp.A[c] * s2;
            continue;
        }
        const float sinterm = std::sin(freq * le_arr[i]);
        for(size_t c = 0; c < J_; ++c) {
            switch(forms_[c]) {
                case ProbForm::Null:
                    probs(i, c) = 1.0f;
                    break;
                case ProbForm::Appearance:
                    probs(i, c) = amp.A[c] * sinterm * sinterm;
                    break;
                case ProbForm::Disappearance:
                    probs(i, c) = 1.0f - amp.A[c] * sinterm * sinterm;
                    break;
            }
        }
    }
    return probs;
}

std::vector<Eigen::MatrixXf> PROsineModel::get_probs_grad(const Eigen::VectorXf &phys, const std::vector<std::vector<float>> &var_arrs) const {
    const auto &le_arr = var_arrs[0];

    SineJacs jac;
    recipe_.jacs(*this, phys, jac);

    constexpr float k = 1.266932679f;
    const float freq = k * jac.dmsq;
    const bool hoisted = (recipe_.grad_style == GradStyle::HoistedPhase);

    std::vector<Eigen::MatrixXf> grads(nparams, Eigen::MatrixXf::Zero(le_arr.size(), J_));
    const std::vector<float> *hw = &var_arrs == &phys_grid ? &phys_axes_hw[0] : nullptr;
    for(size_t i = 0; i < le_arr.size(); ++i) {
        const float le = le_arr[i];
        if(hw && (*hw)[i] > 0) {
            float ds2;
            const float s2 = cell_sin2(freq, le, (*hw)[i], &ds2);
            for(uint8_t c : osc_channels_)
                grads[0](i, c) = jac.Cdm[c] * ds2 * k * jac.ddm;
            for(const SineGradEntry &e : recipe_.grad_entries)
                grads[e.param](i, e.channel) = jac.pre[e.param][e.channel] * s2 * jac.post[e.param][e.channel];
            continue;
        }
        const float x = freq * le;
        const float sinterm = std::sin(x);
        const float s2 = sinterm * sinterm;

        // Delta m^2 column: two legacy association orders (see GradStyle).
        if(hoisted) {
            const float dsin2_ddm = std::sin(2.0f*x) * k * le * jac.ddm;
            for(uint8_t c : osc_channels_)
                grads[0](i, c) = jac.Cdm[c] * dsin2_ddm;
        } else {
            for(uint8_t c : osc_channels_)
                grads[0](i, c) = jac.Cdm[c] * std::sin(2.0f*x) * 1.266932679f * le * jac.ddm;
        }

        // Mixing columns: only the listed structurally non-zero entries are written,
        // so the untouched entries stay exactly Zero as in the legacy code.
        for(const SineGradEntry &e : recipe_.grad_entries)
            grads[e.param](i, e.channel) = jac.pre[e.param][e.channel] * s2 * jac.post[e.param][e.channel];
    }
    return grads;
}

// ------------------------------------------------------------------
// Recipe makers.
//
// LEGACY-VERBATIM blocks: the amps/jacs bodies of the converted models are copied
// character-for-character from the deleted concrete classes (PROmodel2flav.cxx,
// PROmodel3p1.cxx) — including double-precision sub-expressions like
// (1.0+sqrt(1.0-s214))/2.0f — to keep the output bitwise identical.
// ------------------------------------------------------------------

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float LN10 = 2.302585093f;

/// Shared maker for the single-channel two-flavour-like models
/// (SBL_2flav_numudis / _nueapp / _nuedis / _numudis_NC). sign = -1 for disappearance,
/// +1 for appearance; the clamp/chain-factor blocks are the legacy 2-flavour code.
SineModelRecipe make_twoflav(const char *tag, const char *mixing_name, const char *mixing_pretty,
                             const char *channel_name, ProbForm form, float mixing_lb) {
    SineModelRecipe r;
    r.tag = tag;
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {mixing_name, mixing_pretty, "", true, mixing_lb, 0.0f, -10.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {channel_name, form}};
    r.grad_entries = {{1, 1}};
    r.grad_style = GradStyle::InlineTwoFlav;
    const float sign = (form == ProbForm::Appearance) ? 1.0f : -1.0f;
    r.amps = [mixing_name](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float s = m.maybe_convert_log(mixing_name, phys(1));
        if(s > 1) s = 1;
        if(s < 0) s = 0;
        a.dmsq = dmsq;
        a.A[1] = s;
    };
    r.jacs = [mixing_name, sign](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float s = m.maybe_convert_log(mixing_name, phys(1));
        float ddm = m.is_log10[0] ? LN10 * dmsq : 1.0f;
        float dss = m.is_log10[1] ? LN10 * s : 1.0f;
        // Match get_probs' clamp: the clamped parameter has zero local sensitivity.
        if(s > 1) { s = 1; dss = 0; }
        if(s < 0) { s = 0; dss = 0; }
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = sign * s;
        j.pre[1][1] = sign * 1.0f;
        j.post[1][1] = dss;
    };
    return r;
}

/// Full 3+1 (|U|^2 parameterisation) and its NC-disappearance extension.
/// The NC variant stays in the family's parameter language: it adds
/// Uta4sq = |Utau4|^2 (log10), with |Us4|^2 = max(0, 1 - |Ue4|^2 - |Um4|^2 - |Utau4|^2).
SineModelRecipe make_3p1(bool with_nc) {
    SineModelRecipe r;
    r.tag = with_nc ? "SBL_3+1_Usq_NC" : "SBL_3+1_Usq";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {"Ue4^2", "|U_{e4}|^{2}", "", true, -kInf, -1e-4f, -8.0f},
        {"Um4^2", "|U_{#mu4}|^{2}", "", true, -kInf, -1e-4f, -8.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mumu", ProbForm::Disappearance},
                  {"mue", ProbForm::Appearance}, {"ee", ProbForm::Disappearance}};
    r.grad_entries = {{2, 1}, {1, 2}, {2, 2}, {1, 3}};
    r.grad_style = GradStyle::HoistedPhase;
    if(with_nc) {
        r.params.push_back({"Uta4sq", "|U_{#tau4}|^{2}", "", true, -kInf, -1e-4f, -8.0f});
        r.channels.push_back({"mus", ProbForm::Disappearance});
        r.channels.push_back({"es", ProbForm::Disappearance});
        r.channels.push_back({"mutau", ProbForm::Appearance});
        r.channels.push_back({"etau", ProbForm::Appearance});
        // Exact sparsity: A6 = 4 Um Uta has no Ue dependence, A7 = 4 Ue Uta no Um.
        r.grad_entries.insert(r.grad_entries.end(),
            {{1, 4}, {2, 4}, {3, 4}, {1, 5}, {2, 5}, {3, 5}, {2, 6}, {3, 6}, {1, 7}, {3, 7}});
    }
    r.amps = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float Ue4sq = m.maybe_convert_log("Ue4^2", phys(1));
        float Um4sq = m.maybe_convert_log("Um4^2", phys(2));
        a.dmsq = dmsq;
        a.A[1] = 4.0f*Um4sq*(1.0f-Um4sq);
        a.A[2] = 4.0f*Ue4sq*Um4sq;
        a.A[3] = 4.0f*Ue4sq*(1.0f-Ue4sq);
        if(with_nc) {
            float Uta4sq = m.maybe_convert_log("Uta4sq", phys(3));
            float Us4sq = std::max(0.0f, 1.0f - Ue4sq - Um4sq - Uta4sq);
            a.A[4] = 4.0f*Um4sq*Us4sq;
            a.A[5] = 4.0f*Ue4sq*Us4sq;
            a.A[6] = 4.0f*Um4sq*Uta4sq;
            a.A[7] = 4.0f*Ue4sq*Uta4sq;
        }
    };
    r.jacs = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq  = m.maybe_convert_log("dmsq",  phys(0));
        float Ue4sq = m.maybe_convert_log("Ue4^2", phys(1));
        float Um4sq = m.maybe_convert_log("Um4^2", phys(2));
        float ddm = m.is_log10[0] ? LN10 * dmsq  : 1.0f;
        float dUe = m.is_log10[1] ? LN10 * Ue4sq : 1.0f;
        float dUm = m.is_log10[2] ? LN10 * Um4sq : 1.0f;
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = -4.0f * Um4sq * (1.0f - Um4sq);
        j.Cdm[2] =  4.0f * Ue4sq * Um4sq;
        j.Cdm[3] = -4.0f * Ue4sq * (1.0f - Ue4sq);
        j.pre[2][1] = -4.0f * (1.0f - 2.0f*Um4sq); j.post[2][1] = dUm;
        j.pre[1][2] =  4.0f * Um4sq;               j.post[1][2] = dUe;
        j.pre[2][2] =  4.0f * Ue4sq;               j.post[2][2] = dUm;
        j.pre[1][3] = -4.0f * (1.0f - 2.0f*Ue4sq); j.post[1][3] = dUe;
        if(with_nc) {
            float Uta4sq = m.maybe_convert_log("Uta4sq", phys(3));
            float dUta = m.is_log10[3] ? LN10 * Uta4sq : 1.0f;
            float Usraw = 1.0f - Ue4sq - Um4sq - Uta4sq;
            float Us4sq = std::max(0.0f, Usraw);
            // At the max() boundary |Us4|^2 is locally constant (clamp-zero convention).
            // The dU* tails already carry their chain factors, so post stays 1.
            float dUs_dUe  = (Usraw > 0.0f ? -dUe  : 0.0f);
            float dUs_dUm  = (Usraw > 0.0f ? -dUm  : 0.0f);
            float dUs_dUta = (Usraw > 0.0f ? -dUta : 0.0f);
            j.Cdm[4] = -4.0f * Um4sq * Us4sq;
            j.Cdm[5] = -4.0f * Ue4sq * Us4sq;
            j.Cdm[6] =  4.0f * Um4sq * Uta4sq;
            j.Cdm[7] =  4.0f * Ue4sq * Uta4sq;
            // ch 4 (mus, Dis): A4 = 4 Um Us
            j.pre[1][4] = -4.0f*Um4sq*dUs_dUe;               j.post[1][4] = 1.0f;
            j.pre[2][4] = -4.0f*(dUm*Us4sq + Um4sq*dUs_dUm); j.post[2][4] = 1.0f;
            j.pre[3][4] = -4.0f*Um4sq*dUs_dUta;              j.post[3][4] = 1.0f;
            // ch 5 (es, Dis): A5 = 4 Ue Us
            j.pre[1][5] = -4.0f*(dUe*Us4sq + Ue4sq*dUs_dUe); j.post[1][5] = 1.0f;
            j.pre[2][5] = -4.0f*Ue4sq*dUs_dUm;               j.post[2][5] = 1.0f;
            j.pre[3][5] = -4.0f*Ue4sq*dUs_dUta;              j.post[3][5] = 1.0f;
            // ch 6 (mutau, App): A6 = 4 Um Uta
            j.pre[2][6] = 4.0f*dUm*Uta4sq;                   j.post[2][6] = 1.0f;
            j.pre[3][6] = 4.0f*Um4sq*dUta;                   j.post[3][6] = 1.0f;
            // ch 7 (etau, App): A7 = 4 Ue Uta
            j.pre[1][7] = 4.0f*dUe*Uta4sq;                   j.post[1][7] = 1.0f;
            j.pre[3][7] = 4.0f*Ue4sq*dUta;                   j.post[3][7] = 1.0f;
        }
    };
    if(with_nc) {
        // Unitarity extended by the tau row, same style as the base constraint.
        r.constraint = [](const PROsineModel &m, const Eigen::VectorXf &v) {
            const float Ue4sq = m.maybe_convert_log("Ue4^2", v(1));
            const float Um4sq = m.maybe_convert_log("Um4^2", v(2));
            const float Uta4sq = m.maybe_convert_log("Uta4sq", v(3));
            return   ((Ue4sq+Um4sq+Uta4sq)<1 ? 1 : 0);
        };
    } else {
        r.constraint = [](const PROsineModel &m, const Eigen::VectorXf &v) {
            const float Ue4sq = m.maybe_convert_log("Ue4^2", v(1));
            const float Um4sq = m.maybe_convert_log("Um4^2", v(2));
            return   ((Ue4sq+Um4sq)<1 ? 1 : 0);
        };
    }
    return r;
}

/// 3+1 angle parameterisation and its NC-disappearance extension.
/// The NC variant stays in the family's parameter language: it adds
/// cosq34 = cos^2(theta_34) (linear, [0,1], default 1 = all-sterile), splitting
/// |Us4|^2 + |Utau4|^2 = c14^2 c24^2 = c14*(1 - s24) in the model's internal
/// variables (c14 = cos^2 theta_14, s24 = sin^2 theta_24).
SineModelRecipe make_3p1_angles(bool with_nc) {
    SineModelRecipe r;
    r.tag = with_nc ? "SBL_3+1_angles_NC" : "SBL_3+1_angles";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {"sinsq2th14", "sin^{2}2#theta_{14}", "", true, -kInf, -1e-4f, -8.0f},
        {"sinsqth24", "sin^{2}#theta_{24}", "", true, -kInf, -1e-4f, -8.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mumu", ProbForm::Disappearance},
                  {"mue", ProbForm::Appearance}, {"ee", ProbForm::Disappearance}};
    r.grad_entries = {{1, 1}, {2, 1}, {1, 2}, {2, 2}, {1, 3}};
    r.grad_style = GradStyle::HoistedPhase;
    if(with_nc) {
        r.params.push_back({"cosq34", "cos^{2}#theta_{34}", "", false, 0.0f, 1.0f, 1.0f});
        r.channels.push_back({"mus", ProbForm::Disappearance});
        r.channels.push_back({"es", ProbForm::Disappearance});
        r.channels.push_back({"mutau", ProbForm::Appearance});
        r.channels.push_back({"etau", ProbForm::Appearance});
        for(uint8_t c = 4; c <= 7; ++c)
            for(uint8_t p = 1; p <= 3; ++p)
                r.grad_entries.push_back({p, c});
    }
    r.amps = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float s214 = m.maybe_convert_log("sinsq2th14", phys(1));
        float s24 = m.maybe_convert_log("sinsqth24", phys(2));
        float c14 = (1.0+sqrt(1.0-s214))/2.0f;
        a.dmsq = dmsq;
        a.A[1] = 4.0f*c14*s24*(1.0f-c14*s24);
        a.A[2] = s214*s24;
        a.A[3] = s214;
        if(with_nc) {
            float c34 = m.maybe_convert_log("cosq34", phys(3));
            float off = c14*(1.0f-s24);            // |Us4|^2 + |Utau4|^2 = c14^2 c24^2
            float mu_off = 4.0f*(c14*s24)*off;     // 4 |Um4|^2 (|Us4|^2 + |Utau4|^2)
            float e_off  = 4.0f*(1.0f-c14)*off;    // 4 |Ue4|^2 (|Us4|^2 + |Utau4|^2)
            a.A[4] = mu_off*c34;
            a.A[5] = e_off*c34;
            a.A[6] = mu_off*(1.0f-c34);
            a.A[7] = e_off*(1.0f-c34);
        }
    };
    r.jacs = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float s214 = m.maybe_convert_log("sinsq2th14", phys(1));
        float s24  = m.maybe_convert_log("sinsqth24", phys(2));
        float root = std::sqrt(std::max(0.0f, 1.0f - s214));
        float c14  = (1.0f + root) / 2.0f;
        float ddm   = m.is_log10[0] ? LN10 * dmsq : 1.0f;
        float ds214 = m.is_log10[1] ? LN10 * s214 : 1.0f;
        float ds24  = m.is_log10[2] ? LN10 * s24  : 1.0f;
        // A = c14 * s24 (the |Um4|^2 of Pmumu); dc14/ds214 = -1/(4 root).
        float A = c14 * s24;
        float dA_ds214 = (root > 0.0f ? -s24 / (4.0f * root) : 0.0f) * ds214;
        float dA_ds24  = c14 * ds24;
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = -4.0f * A * (1.0f - A);
        j.Cdm[2] = s214 * s24;
        j.Cdm[3] = -s214;
        j.pre[1][1] = -4.0f * (1.0f - 2.0f*A); j.post[1][1] = dA_ds214;
        j.pre[2][1] = -4.0f * (1.0f - 2.0f*A); j.post[2][1] = dA_ds24;
        j.pre[1][2] = s24;                     j.post[1][2] = ds214;
        j.pre[2][2] = s214;                    j.post[2][2] = ds24;
        j.pre[1][3] = -1.0f;                   j.post[1][3] = ds214;
        if(with_nc) {
            float c34 = m.maybe_convert_log("cosq34", phys(3));  // linear, chain factor 1
            float Ue = 1.0f - c14;                               // |Ue4|^2 = sin^2 theta_14
            float off = c14*(1.0f-s24);
            float mu_off = 4.0f*A*off;
            float e_off  = 4.0f*Ue*off;
            // Physical partials via product rule (chain factors ride in post).
            float dc14_phys = (root > 0.0f ? -1.0f/(4.0f*root) : 0.0f);
            float doff_ds214 = (1.0f-s24)*dc14_phys;
            float doff_ds24  = -c14;
            float dmu_off_ds214 = 4.0f*(s24*dc14_phys*off + A*doff_ds214);
            float dmu_off_ds24  = 4.0f*(c14*off + A*doff_ds24);
            float de_off_ds214  = 4.0f*(-dc14_phys*off + Ue*doff_ds214);
            float de_off_ds24   = 4.0f*(Ue*doff_ds24);
            j.Cdm[4] = -mu_off*c34;
            j.Cdm[5] = -e_off*c34;
            j.Cdm[6] = mu_off*(1.0f-c34);
            j.Cdm[7] = e_off*(1.0f-c34);
            // Disappearance channels contribute -dA * s2, appearance +dA * s2.
            j.pre[1][4] = -(dmu_off_ds214*c34);      j.post[1][4] = ds214;
            j.pre[1][5] = -(de_off_ds214*c34);       j.post[1][5] = ds214;
            j.pre[1][6] = dmu_off_ds214*(1.0f-c34);  j.post[1][6] = ds214;
            j.pre[1][7] = de_off_ds214*(1.0f-c34);   j.post[1][7] = ds214;
            j.pre[2][4] = -(dmu_off_ds24*c34);       j.post[2][4] = ds24;
            j.pre[2][5] = -(de_off_ds24*c34);        j.post[2][5] = ds24;
            j.pre[2][6] = dmu_off_ds24*(1.0f-c34);   j.post[2][6] = ds24;
            j.pre[2][7] = de_off_ds24*(1.0f-c34);    j.post[2][7] = ds24;
            // d/d cosq34: dA4 = mu_off, dA6 = -mu_off (likewise e_off) — all four
            // entries come out -mu_off/-e_off after the Dis/App sign.
            j.pre[3][4] = -mu_off; j.post[3][4] = 1.0f;
            j.pre[3][5] = -e_off;  j.post[3][5] = 1.0f;
            j.pre[3][6] = -mu_off; j.post[3][6] = 1.0f;
            j.pre[3][7] = -e_off;  j.post[3][7] = 1.0f;
        }
    };
    r.constraint = [](const PROsineModel &, const Eigen::VectorXf &) { return 1; };
    return r;
}

/// 3A (nue-disappearance parameterisation) and its NC-disappearance extension.
/// with_nc adds cosq34 = cos^2(theta_34) (linear, [0,1], default 1) and the four
/// NC channels; channels 1-3 share the legacy-verbatim 3A expressions either way.
SineModelRecipe make_3p1_3A(bool with_nc) {
    SineModelRecipe r;
    r.tag = with_nc ? "SBL_3+1_sinsq2thee_NC" : "SBL_3+1_sinsq2thee";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {"sinsq2thee", "sin^{2}2#theta_{ee}", "", true, -kInf, -1e-3f, -8.0f},
        {"sinsqth24", "sin^{2}#theta_{24}", "", true, -kInf, -1e-3f, -8.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mumu", ProbForm::Disappearance},
                  {"mue", ProbForm::Appearance}, {"ee", ProbForm::Disappearance}};
    r.grad_entries = {{1, 1}, {2, 1}, {1, 2}, {2, 2}, {1, 3}};
    r.grad_style = GradStyle::HoistedPhase;
    if(with_nc) {
        // cosq34 = 1 sends all of the off-diagonal strength |Us4|^2+|Utau4|^2 to
        // sterile (maximal NC deficit); cosq34 = 0 sends it all to nu_tau.
        r.params.push_back({"cosq34", "cos^{2}#theta_{34}", "", false, 0.0f, 1.0f, 1.0f});
        r.channels.push_back({"mus", ProbForm::Disappearance});
        r.channels.push_back({"es", ProbForm::Disappearance});
        r.channels.push_back({"mutau", ProbForm::Appearance});
        r.channels.push_back({"etau", ProbForm::Appearance});
        for(uint8_t c = 4; c <= 7; ++c)
            for(uint8_t p = 1; p <= 3; ++p)
                r.grad_entries.push_back({p, c});
    }
    r.amps = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float sinsq2thee = m.maybe_convert_log("sinsq2thee", phys(1));
        float sinsqth24 = m.maybe_convert_log("sinsqth24", phys(2));
        float Um4sq = sinsqth24/2.0*(1.0+sqrt(1.0f- sinsq2thee));
        float sinsq2thmue = sinsqth24*sinsq2thee;
        a.dmsq = dmsq;
        a.A[1] = 4.0f*Um4sq*(1.0f-Um4sq);
        a.A[2] = sinsq2thmue;
        a.A[3] = sinsq2thee;
        if(with_nc) {
            // Split of the off-diagonal amplitudes 4|Ua4|^2 (|Us4|^2 + |Utau4|^2)
            // = 4|Ua4|^2 c14^2 c24^2 into sterile (cosq34) and tau (1-cosq34) parts.
            float q = std::sqrt(std::max(0.0f, 1.0f - sinsq2thee));
            float u = 1.0f + q;
            float c34 = m.maybe_convert_log("cosq34", phys(3));
            float mu_off = sinsqth24*(1.0f-sinsqth24)*(u*u);
            float e_off = (1.0f-sinsqth24)*sinsq2thee;
            a.A[4] = mu_off*c34;
            a.A[5] = e_off*c34;
            a.A[6] = mu_off*(1.0f-c34);
            a.A[7] = e_off*(1.0f-c34);
        }
    };
    r.jacs = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float see  = m.maybe_convert_log("sinsq2thee", phys(1));
        float s24  = m.maybe_convert_log("sinsqth24", phys(2));
        float root = std::sqrt(std::max(0.0f, 1.0f - see));
        float Um4sq = s24 / 2.0f * (1.0f + root);
        float smue  = s24 * see;
        float ddm  = m.is_log10[0] ? LN10 * dmsq : 1.0f;
        float dsee = m.is_log10[1] ? LN10 * see  : 1.0f;
        float ds24 = m.is_log10[2] ? LN10 * s24  : 1.0f;
        float dUm_dsee = (root > 0.0f ? -s24 / (4.0f * root) : 0.0f) * dsee;
        float dUm_ds24 = (1.0f + root) / 2.0f * ds24;
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = -4.0f * Um4sq * (1.0f - Um4sq);
        j.Cdm[2] = smue;
        j.Cdm[3] = -see;
        j.pre[1][1] = -4.0f * (1.0f - 2.0f*Um4sq); j.post[1][1] = dUm_dsee;
        j.pre[2][1] = -4.0f * (1.0f - 2.0f*Um4sq); j.post[2][1] = dUm_ds24;
        j.pre[1][2] = s24;                         j.post[1][2] = dsee;
        j.pre[2][2] = see;                         j.post[2][2] = ds24;
        j.pre[1][3] = -1.0f;                       j.post[1][3] = dsee;
        if(with_nc) {
            float c34 = m.maybe_convert_log("cosq34", phys(3));  // linear, chain factor 1
            float u = 1.0f + root;
            float mu_off = s24*(1.0f-s24)*(u*u);
            float e_off = (1.0f-s24)*see;
            // Physical partials of the off-diagonal amplitudes (du/dsee = -1/(2 root)).
            float dmu_off_dsee = (root > 0.0f ? -s24*(1.0f-s24)*u/root : 0.0f);
            float dmu_off_ds24 = (1.0f-2.0f*s24)*(u*u);
            float de_off_dsee = (1.0f-s24);
            float de_off_ds24 = -see;
            j.Cdm[4] = -mu_off*c34;
            j.Cdm[5] = -e_off*c34;
            j.Cdm[6] = mu_off*(1.0f-c34);
            j.Cdm[7] = e_off*(1.0f-c34);
            // Disappearance channels contribute -dA * s2, appearance +dA * s2;
            // chain factors ride in post.
            j.pre[1][4] = -(dmu_off_dsee*c34);      j.post[1][4] = dsee;
            j.pre[1][5] = -(de_off_dsee*c34);       j.post[1][5] = dsee;
            j.pre[1][6] = dmu_off_dsee*(1.0f-c34);  j.post[1][6] = dsee;
            j.pre[1][7] = de_off_dsee*(1.0f-c34);   j.post[1][7] = dsee;
            j.pre[2][4] = -(dmu_off_ds24*c34);      j.post[2][4] = ds24;
            j.pre[2][5] = -(de_off_ds24*c34);       j.post[2][5] = ds24;
            j.pre[2][6] = dmu_off_ds24*(1.0f-c34);  j.post[2][6] = ds24;
            j.pre[2][7] = de_off_ds24*(1.0f-c34);   j.post[2][7] = ds24;
            // d/d cosq34: dA4 = mu_off, dA6 = -mu_off (and likewise e_off) — all four
            // entries come out -mu_off/-e_off after the Dis/App sign.
            j.pre[3][4] = -mu_off; j.post[3][4] = 1.0f;
            j.pre[3][5] = -e_off;  j.post[3][5] = 1.0f;
            j.pre[3][6] = -mu_off; j.post[3][6] = 1.0f;
            j.pre[3][7] = -e_off;  j.post[3][7] = 1.0f;
        }
    };
    r.constraint = [](const PROsineModel &, const Eigen::VectorXf &) { return 1; };
    return r;
}

/// 3B (numu-disappearance parameterisation) and its NC-disappearance extension.
SineModelRecipe make_3p1_3B(bool with_nc) {
    SineModelRecipe r;
    r.tag = with_nc ? "SBL_3+1_sinsq2thmumu_NC" : "SBL_3+1_sinsq2thmumu";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {"sinsq2thmumu", "sin^{2}2#theta_{#mu#mu}", "", true, -kInf, -1e-3f, -8.0f},
        {"sB", "sB", "", true, -kInf, -1e-3f, -8.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mumu", ProbForm::Disappearance},
                  {"mue", ProbForm::Appearance}, {"ee", ProbForm::Disappearance}};
    r.grad_entries = {{1, 1}, {1, 2}, {2, 2}, {1, 3}, {2, 3}};
    r.grad_style = GradStyle::HoistedPhase;
    if(with_nc) {
        r.params.push_back({"cosq34", "cos^{2}#theta_{34}", "", false, 0.0f, 1.0f, 1.0f});
        r.channels.push_back({"mus", ProbForm::Disappearance});
        r.channels.push_back({"es", ProbForm::Disappearance});
        r.channels.push_back({"mutau", ProbForm::Appearance});
        r.channels.push_back({"etau", ProbForm::Appearance});
        for(uint8_t c = 4; c <= 7; ++c)
            for(uint8_t p = 1; p <= 3; ++p)
                r.grad_entries.push_back({p, c});
    }
    r.amps = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float sinsq2thmumu = m.maybe_convert_log("sinsq2thmumu", phys(1));
        float sB = m.maybe_convert_log("sB", phys(2));
        float Ue4sq = (sB/2.0)*(1.0+sqrt(1.0f-sinsq2thmumu));
        a.dmsq = dmsq;
        a.A[1] = sinsq2thmumu;
        a.A[2] = sB*sinsq2thmumu;
        a.A[3] = 4.0f*(1-Ue4sq)*Ue4sq;
        if(with_nc) {
            // With q = sqrt(1 - s2mumu), Um4sq = (1-q)/2 and
            // 2(1-Ue4sq) - 1 + q = 2(1 - Ue4sq - Um4sq), so
            // mu_off = 4 Um4sq (|Us4|^2 + |Utau4|^2), split by cosq34.
            float q = std::sqrt(std::max(0.0f, 1.0f - sinsq2thmumu));
            float bracket = 2.0f*(1.0f - Ue4sq) - 1.0f + q;
            float mu_off = (1.0f - q)*bracket;
            float e_off = 2.0f*Ue4sq*bracket;
            float c34 = m.maybe_convert_log("cosq34", phys(3));
            a.A[4] = mu_off*c34;
            a.A[5] = e_off*c34;
            a.A[6] = mu_off*(1.0f-c34);
            a.A[7] = e_off*(1.0f-c34);
        }
    };
    r.jacs = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float smm  = m.maybe_convert_log("sinsq2thmumu", phys(1));
        float sB   = m.maybe_convert_log("sB", phys(2));
        float root = std::sqrt(std::max(0.0f, 1.0f - smm));
        float Ue4sq = (sB / 2.0f) * (1.0f + root);
        float ddm  = m.is_log10[0] ? LN10 * dmsq : 1.0f;
        float dsmm = m.is_log10[1] ? LN10 * smm  : 1.0f;
        float dsB  = m.is_log10[2] ? LN10 * sB   : 1.0f;
        float dUe_dsmm = (root > 0.0f ? -sB / (4.0f * root) : 0.0f) * dsmm;
        float dUe_dsB  = (1.0f + root) / 2.0f * dsB;
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = -smm;
        j.Cdm[2] = sB * smm;
        j.Cdm[3] = -4.0f * Ue4sq * (1.0f - Ue4sq);
        j.pre[1][1] = -1.0f;                       j.post[1][1] = dsmm;
        j.pre[1][2] = sB;                          j.post[1][2] = dsmm;
        j.pre[2][2] = smm;                         j.post[2][2] = dsB;
        j.pre[1][3] = -4.0f * (1.0f - 2.0f*Ue4sq); j.post[1][3] = dUe_dsmm;
        j.pre[2][3] = -4.0f * (1.0f - 2.0f*Ue4sq); j.post[2][3] = dUe_dsB;
        if(with_nc) {
            float c34 = m.maybe_convert_log("cosq34", phys(3));  // linear, chain factor 1
            float q = root;
            float bracket = 2.0f*(1.0f - Ue4sq) - 1.0f + q;
            float mu_off = (1.0f - q)*bracket;
            float e_off = 2.0f*Ue4sq*bracket;
            // Physical partials (chain factors applied via post below).
            float dq_dsmm_phys  = (root > 0.0f ? -1.0f/(2.0f*root) : 0.0f);
            float dUe_dsmm_phys = (root > 0.0f ? -sB/(4.0f*root) : 0.0f);
            float dUe_dsB_phys  = (1.0f + root) / 2.0f;
            float dbr_dsmm = -2.0f*dUe_dsmm_phys + dq_dsmm_phys;
            float dbr_dsB  = -2.0f*dUe_dsB_phys;
            float dmu_off_dsmm = -dq_dsmm_phys*bracket + (1.0f-q)*dbr_dsmm;
            float dmu_off_dsB  = (1.0f-q)*dbr_dsB;
            float de_off_dsmm  = 2.0f*(dUe_dsmm_phys*bracket + Ue4sq*dbr_dsmm);
            float de_off_dsB   = 2.0f*(dUe_dsB_phys*bracket + Ue4sq*dbr_dsB);
            j.Cdm[4] = -mu_off*c34;
            j.Cdm[5] = -e_off*c34;
            j.Cdm[6] = mu_off*(1.0f-c34);
            j.Cdm[7] = e_off*(1.0f-c34);
            j.pre[1][4] = -(dmu_off_dsmm*c34);      j.post[1][4] = dsmm;
            j.pre[1][5] = -(de_off_dsmm*c34);       j.post[1][5] = dsmm;
            j.pre[1][6] = dmu_off_dsmm*(1.0f-c34);  j.post[1][6] = dsmm;
            j.pre[1][7] = de_off_dsmm*(1.0f-c34);   j.post[1][7] = dsmm;
            j.pre[2][4] = -(dmu_off_dsB*c34);       j.post[2][4] = dsB;
            j.pre[2][5] = -(de_off_dsB*c34);        j.post[2][5] = dsB;
            j.pre[2][6] = dmu_off_dsB*(1.0f-c34);   j.post[2][6] = dsB;
            j.pre[2][7] = de_off_dsB*(1.0f-c34);    j.post[2][7] = dsB;
            j.pre[3][4] = -mu_off; j.post[3][4] = 1.0f;
            j.pre[3][5] = -e_off;  j.post[3][5] = 1.0f;
            j.pre[3][6] = -mu_off; j.post[3][6] = 1.0f;
            j.pre[3][7] = -e_off;  j.post[3][7] = 1.0f;
        }
    };
    r.constraint = [](const PROsineModel &, const Eigen::VectorXf &v) {
        float sinsq2thmumu = std::pow(10.0f, v(1));  // sin^2 2theta_mumu
        float sB = std::pow(10.0f, v(2));                   // ratio parameter
        float rad = 1.0f - sinsq2thmumu;
        float Um4sq = (1.0f - std::sqrt(rad)) / 2.0f;
        float Ue4sq = sB * (1.0f - Um4sq);     // from definition of sB
        return Um4sq + Ue4sq < 0.999 ? 1 :0;  // allowed
    };
    return r;
}

/// 3C (numu->nue appearance parameterisation) and its NC-disappearance extension.
/// The NC variant fits Uta4sq = |Utau4|^2 directly (log10), with
/// |Us4|^2 = max(0, 1 - |Ue4|^2 - |Um4|^2 - |Utau4|^2).
SineModelRecipe make_3p1_3C(bool with_nc) {
    SineModelRecipe r;
    r.tag = with_nc ? "SBL_3+1_sinsq2thmue_NC" : "SBL_3+1_sinsq2thmue";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {"sinsq2thmue", "sin^{2}2#theta_{#mue}", "", true, -kInf, -1e-3f, -8.0f},
        {"xi", "#xi", "", false, -10.0f, 10.0f, 0.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mumu", ProbForm::Disappearance},
                  {"mue", ProbForm::Appearance}, {"ee", ProbForm::Disappearance}};
    r.grad_entries = {{1, 1}, {2, 1}, {1, 2}, {1, 3}, {2, 3}};
    r.grad_style = GradStyle::HoistedPhase;
    if(with_nc) {
        r.params.push_back({"Uta4sq", "|U_{#tau4}|^{2}", "", true, -kInf, -1e-3f, -8.0f});
        r.channels.push_back({"mus", ProbForm::Disappearance});
        r.channels.push_back({"es", ProbForm::Disappearance});
        r.channels.push_back({"mutau", ProbForm::Appearance});
        r.channels.push_back({"etau", ProbForm::Appearance});
        for(uint8_t c = 4; c <= 7; ++c)
            for(uint8_t p = 1; p <= 3; ++p)
                r.grad_entries.push_back({p, c});
    }
    r.amps = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float sinsq2thmue = m.maybe_convert_log("sinsq2thmue", phys(1));
        float xi = m.maybe_convert_log("xi", phys(2));
        float sqrtsin = std::sqrt(sinsq2thmue);
        float Um4sq=(std::exp(-xi) *sqrtsin ) / 2.0;
        float Ue4sq=(std::exp(xi) *sqrtsin) / 2.0;
        a.dmsq = dmsq;
        a.A[1] = 4.0f*(1-Um4sq)*Um4sq;
        a.A[2] = sinsq2thmue;
        a.A[3] = 4.0f*(1-Ue4sq)*Ue4sq;
        if(with_nc) {
            float Uta4sq = m.maybe_convert_log("Uta4sq", phys(3));
            float Us4sq = std::max(0.0f, 1.0f - Ue4sq - Um4sq - Uta4sq);
            a.A[4] = 4.0f*Um4sq*Us4sq;
            a.A[5] = 4.0f*Ue4sq*Us4sq;
            a.A[6] = 4.0f*Um4sq*Uta4sq;
            a.A[7] = 4.0f*Ue4sq*Uta4sq;
        }
    };
    r.jacs = [with_nc](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float smue = m.maybe_convert_log("sinsq2thmue", phys(1));
        float xi   = m.maybe_convert_log("xi", phys(2));
        float sqrtsin = std::sqrt(std::max(0.0f, smue));
        float Um4sq = std::exp(-xi) * sqrtsin / 2.0f;
        float Ue4sq = std::exp( xi) * sqrtsin / 2.0f;
        float ddm   = m.is_log10[0] ? LN10 * dmsq : 1.0f;
        float dsmue = m.is_log10[1] ? LN10 * smue : 1.0f;
        float dxi   = m.is_log10[2] ? LN10 * xi   : 1.0f;
        // d sqrt(smue) / d(internal smue): for log10 params LN10*sqrt/2 (finite at 0).
        float dsqrt = m.is_log10[1] ? LN10 * sqrtsin / 2.0f : (sqrtsin > 0.0f ? 1.0f / (2.0f * sqrtsin) : 0.0f);
        float dUm_dsmue = std::exp(-xi) * dsqrt / 2.0f, dUm_dxi = -Um4sq * dxi;
        float dUe_dsmue = std::exp( xi) * dsqrt / 2.0f, dUe_dxi =  Ue4sq * dxi;
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = -4.0f * Um4sq * (1.0f - Um4sq);
        j.Cdm[2] = smue;
        j.Cdm[3] = -4.0f * Ue4sq * (1.0f - Ue4sq);
        j.pre[1][1] = -4.0f * (1.0f - 2.0f*Um4sq); j.post[1][1] = dUm_dsmue;
        j.pre[2][1] = -4.0f * (1.0f - 2.0f*Um4sq); j.post[2][1] = dUm_dxi;
        j.pre[1][2] = 1.0f;                        j.post[1][2] = dsmue;
        j.pre[1][3] = -4.0f * (1.0f - 2.0f*Ue4sq); j.post[1][3] = dUe_dsmue;
        j.pre[2][3] = -4.0f * (1.0f - 2.0f*Ue4sq); j.post[2][3] = dUe_dxi;
        if(with_nc) {
            float Uta4sq = m.maybe_convert_log("Uta4sq", phys(3));
            float dUta = m.is_log10[3] ? LN10 * Uta4sq : 1.0f;
            float Usraw = 1.0f - Ue4sq - Um4sq - Uta4sq;
            float Us4sq = std::max(0.0f, Usraw);
            // At the max() boundary |Us4|^2 is locally constant (clamp-zero convention).
            // The dU*_d* tails already carry their chain factors, so post stays 1.
            float dUs_dsmue = (Usraw > 0.0f ? -(dUe_dsmue + dUm_dsmue) : 0.0f);
            float dUs_dxi   = (Usraw > 0.0f ? -(dUe_dxi + dUm_dxi) : 0.0f);
            float dUs_dUta  = (Usraw > 0.0f ? -dUta : 0.0f);
            j.Cdm[4] = -4.0f * Um4sq * Us4sq;
            j.Cdm[5] = -4.0f * Ue4sq * Us4sq;
            j.Cdm[6] =  4.0f * Um4sq * Uta4sq;
            j.Cdm[7] =  4.0f * Ue4sq * Uta4sq;
            // ch 4 (mus, Dis): A4 = 4 Um Us
            j.pre[1][4] = -4.0f*(dUm_dsmue*Us4sq + Um4sq*dUs_dsmue); j.post[1][4] = 1.0f;
            j.pre[2][4] = -4.0f*(dUm_dxi*Us4sq + Um4sq*dUs_dxi);     j.post[2][4] = 1.0f;
            j.pre[3][4] = -4.0f*Um4sq*dUs_dUta;                      j.post[3][4] = 1.0f;
            // ch 5 (es, Dis): A5 = 4 Ue Us
            j.pre[1][5] = -4.0f*(dUe_dsmue*Us4sq + Ue4sq*dUs_dsmue); j.post[1][5] = 1.0f;
            j.pre[2][5] = -4.0f*(dUe_dxi*Us4sq + Ue4sq*dUs_dxi);     j.post[2][5] = 1.0f;
            j.pre[3][5] = -4.0f*Ue4sq*dUs_dUta;                      j.post[3][5] = 1.0f;
            // ch 6 (mutau, App): A6 = 4 Um Uta
            j.pre[1][6] = 4.0f*dUm_dsmue*Uta4sq;                     j.post[1][6] = 1.0f;
            j.pre[2][6] = 4.0f*dUm_dxi*Uta4sq;                       j.post[2][6] = 1.0f;
            j.pre[3][6] = 4.0f*Um4sq*dUta;                           j.post[3][6] = 1.0f;
            // ch 7 (etau, App): A7 = 4 Ue Uta
            j.pre[1][7] = 4.0f*dUe_dsmue*Uta4sq;                     j.post[1][7] = 1.0f;
            j.pre[2][7] = 4.0f*dUe_dxi*Uta4sq;                       j.post[2][7] = 1.0f;
            j.pre[3][7] = 4.0f*Ue4sq*dUta;                           j.post[3][7] = 1.0f;
        }
    };
    if(with_nc) {
        // Unitarity extended by the tau row: |Ue4|^2 + |Um4|^2 + |Utau4|^2 < 0.999,
        // with sqrt(s2mue) cosh(xi) = |Ue4|^2 + |Um4|^2.
        r.constraint = [](const PROsineModel &m, const Eigen::VectorXf &v) {
            const float sinsq2thmue = m.maybe_convert_log("sinsq2thmue", v(1));
            const float xi = m.maybe_convert_log("xi", v(2));
            const float Uta4sq = m.maybe_convert_log("Uta4sq", v(3));
            return (std::sqrt(std::max(0.0f, sinsq2thmue))*std::cosh(xi) + Uta4sq < 0.999f ? 1 : 0);
        };
    } else {
        r.constraint = [](const PROsineModel &m, const Eigen::VectorXf &v) {
            const float sinsq2thmue = m.maybe_convert_log("sinsq2thmue", v(1));
            const float xi = m.maybe_convert_log("xi", v(2));
            return   (std::sqrt(sinsq2thmue)*std::cosh(xi)<0.999 ? 1 : 0);
        };
    }
    return r;
}

/// SBL_3+1_nueeff: 3+1 reparameterised around the effective BNB nu_e amplitude,
/// nueeff_amp. Everything is written in the oscillation amplitudes the channels use,
/// sinsq2thee = sin^2 2theta_ee and sinsq2thmue = sin^2 2theta_mue; every symbol below
/// is spelled as the variable that holds it in the code.
///
/// WHAT nueeff_amp IS. The BNB nu_e sample is intrinsic nu_e that survive plus nu_mu
/// that appear as nu_e. With S = sin^2(Delta m^2_41 L / 4E):
///     N_obs(nue) = N_beam(nue) P_ee + N_beam(numu) P_mue
///                = N_beam(nue) (1 - sinsq2thee S) + N_beam(numu) sinsq2thmue S
///     [N_obs(nue) - N_beam(nue)] / N_beam(nue)
///                = (amp_ratio * sinsq2thmue - sinsq2thee) S,
/// with amp_ratio = N_beam(numu)/N_beam(nue) ~ 200 for the BNB. The bracket is
///     nueeff_amp = amp_ratio * sinsq2thmue - sinsq2thee.
///
/// THE PHYSICAL REGION. In 3+1, sinsq2thee = sin^2 2theta_14 and
/// sinsq2thmue = sin^2 2theta_14 sin^2 theta_24, so the physical points are exactly
/// the triangle
///     0 <= sinsq2thmue <= sinsq2thee <= 1
/// (sin^2 theta_24 = sinsq2thmue / sinsq2thee runs over [0,1]). Its corners give
/// nueeff_amp in [-1, amp_ratio - 1].
///
/// WHY (nueeff_amp, f14) IS A GOOD COORDINATE SYSTEM. nueeff_amp is linear in the two
/// amplitudes, so fixing it picks a straight line,
///
///     sinsq2thmue = (nueeff_amp + sinsq2thee) / amp_ratio,
///
/// and points on it are labelled by sinsq2thee alone. Which sinsq2thee keep the point
/// inside the triangle?
///     sinsq2thmue <= sinsq2thee  <=>  sinsq2thee >= nueeff_amp / (amp_ratio - 1)
///     sinsq2thmue >= 0           <=>  sinsq2thee >= -nueeff_amp
/// (for nueeff_amp > 0 only the first can bind, for nueeff_amp < 0 only the second).
/// So the line crosses the triangle in ONE segment, sinsq2thee in [min_sinsq2thee, 1]:
///     min_sinsq2thee = nueeff_amp / (amp_ratio - 1)   (nueeff_amp > 0),
///     min_sinsq2thee = -nueeff_amp                    (nueeff_amp < 0).
/// At nueeff_amp = 0 the line is sinsq2thmue = sinsq2thee / amp_ratio, starting at the
/// origin: min_sinsq2thee = 0, and the whole segment sinsq2thee in (0, 1] is physical
/// (nu_e appearance and disappearance cancel in the BNB nu_e sample, but nu_mu
/// disappearance does not vanish).
///
/// Any one-to-one map of a fixed box [0,1] onto that segment is a valid complementary
/// parameter: no constraint is needed, no point of the box is wasted, and nothing
/// physical is missed. We use the map that is linear in log sinsq2thee
/// (min_sinsq2thee can be many decades below 1, e.g. 5e-6 at nueeff_amp = 1e-3, and
/// log spacing spreads those decades evenly). A log map needs a lower end above 0, so
/// the lower end is floored at kFloorSinsq2thee = 1e-12:
///
///     lower_sinsq2thee = max(min_sinsq2thee, kFloorSinsq2thee),
///     sinsq2thee  = lower_sinsq2thee^(1 - f14) = exp((1 - f14) * log_lower_sinsq2thee),
///     sinsq2thmue = (nueeff_amp + sinsq2thee) / amp_ratio,        f14 in [0,1]
///
/// (the name f14 because sinsq2thee = sin^2 2theta_14). The floor only drops points
/// with sinsq2thee < 1e-12, which no experiment can see, and it makes nueeff_amp = 0 an
/// ordinary value: there f14 runs along the whole cancellation line. f14 = 1 gives
/// sinsq2thee = 1; f14 = 0 gives the lower end of the segment: on the triangle's edge
/// sinsq2thmue = sinsq2thee (nueeff_amp > 0) or sinsq2thmue = 0, pure nu_e disappearance
/// (nueeff_amp < 0), or, when the floor is active (|nueeff_amp| <~ 1e-12 * amp_ratio),
/// sinsq2thee = 1e-12, i.e. no oscillation for any practical purpose. Together,
/// (nueeff_amp, f14) <-> (sinsq2thee, sinsq2thmue) is one-to-one on the whole triangle
/// (minus sinsq2thee < 1e-12), so a scan in (nueeff_amp, dmsq) that profiles f14 is
/// exactly the 3+1 profile over every physical point with that nueeff_amp.
///
/// nu_mu disappearance needs |U_mu4|^2, which is not a function of nueeff_amp alone:
///     |U_e4|^2  = (1 - sqrt(1 - sinsq2thee)) / 2 = sinsq2thee / (2 (1 + sqrt(1 - sinsq2thee))),
///     |U_mu4|^2 = sinsq2thmue / (4 |U_e4|^2),
///     sin^2 2theta_mumu = 4 |U_mu4|^2 (1 - |U_mu4|^2).
///
/// Parameters (internal space):
///   0 dmsq          log10 Delta m^2.
///   1 asinh_nueeff  asinh(nueeff_amp / amp_linthresh): a smooth symlog (linear for
///                   |nueeff_amp| << amp_linthresh, ~log beyond), so a linear axis in
///                   ROOT plots shows both signs and many decades. Bounds
///                   [asinh(-1/amp_linthresh), asinh((amp_ratio-1)/amp_linthresh)], i.e.
///                   nueeff_amp in [-1, amp_ratio - 1], the whole triangle.
///   2 f14           the complementary parameter above (profile it).
///
/// Defaults: asinh_nueeff = asinh(-kFloorSinsq2thee / amp_linthresh), f14 = 0, which
/// gives sinsq2thee = 1e-12 and sinsq2thmue = 0 (so |U_mu4|^2 = 0): no oscillation.
/// (asinh_nueeff = 0 is not the null: nueeff_amp = 0 is the cancellation line, where
/// f14 = 0 gives sinsq2thmue = sinsq2thee / amp_ratio, i.e. |U_mu4|^2 ~ 1/(amp_ratio)
/// and nu_mu disappearance.)
///
/// Note nueeff_amp >= 0 always needs sinsq2thmue >= sinsq2thee / amp_ratio, i.e.
/// sin^2 theta_24 >= 1/amp_ratio, so any point with sinsq2thee not tiny there carries
/// nu_mu disappearance of roughly 2/amp_ratio to 4/amp_ratio; that is physics, not the
/// parameterisation. The map has a kink where the floor switches on
/// (min_sinsq2thee = 1e-12); away from it, d sinsq2thee / d nueeff_amp
/// = (1 - f14) sinsq2thee / nueeff_amp.
/// XML options: amp_ratio (default 200), amp_linthresh (default 1).
SineModelRecipe make_3p1_nueeff() {
    // Floor on the lower end of the sinsq2thee segment (see "nueeff_amp = 0" above).
    static constexpr double kFloorSinsq2thee = 1e-12;
    SineModelRecipe r;
    r.tag = "SBL_3+1_nueeff";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        // Bounds and default are replaced in setup from the options; table values are A=200, L=1.
        {"asinh_nueeff", "sinh^{-1}(x_{e}^{eff}/L)", "", false, -0.8813736f, 5.9914646f, 0.0f},
        {"f14", "f_{14}", "", false, 0.0f, 1.0f, 0.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mumu", ProbForm::Disappearance},
                  {"mue", ProbForm::Appearance}, {"ee", ProbForm::Disappearance}};
    r.grad_entries = {{1, 1}, {2, 1}, {1, 2}, {2, 2}, {1, 3}, {2, 3}};
    r.grad_style = GradStyle::HoistedPhase;
    r.options = {{"amp_ratio", 200.0f}, {"amp_linthresh", 1.0f}};
    r.setup = [](PROsineModel &m) {
        const float amp_ratio = m.option(0), amp_linthresh = m.option(1);
        if(!(amp_ratio > 1.0f) || !(amp_linthresh > 0.0f)) {
            log<LOG_ERROR>(L"%1% || SBL_3+1_nueeff needs amp_ratio > 1 and amp_linthresh > 0 (got %2%, %3%). Terminating.")
                % __func__ % amp_ratio % amp_linthresh;
            throw std::runtime_error("SBL_3+1_nueeff: bad options");
        }
        m.lb(1) = std::asinh(-1.0f / amp_linthresh);
        m.ub(1) = std::asinh((amp_ratio - 1.0f) / amp_linthresh);
        // Default: the no-oscillation point (sinsq2thee = kFloorSinsq2thee, sinsq2thmue = 0
        // at f14 = 0; see "Defaults" above).
        m.default_val(1) = (float)std::asinh(-kFloorSinsq2thee / amp_linthresh);
        log<LOG_INFO>(L"%1% || SBL_3+1_nueeff: nueeff_amp = %2%*sinsq2thmue - sinsq2thee, asinh_nueeff = asinh(nueeff_amp/%3%) in [%4%, %5%] (nueeff_amp in [-1, %6%])")
            % __func__ % amp_ratio % amp_linthresh % m.lb(1) % m.ub(1) % (amp_ratio - 1.0f);
    };

    // Oscillation amplitudes and |U_mu4|^2, with their derivatives w.r.t. the internal
    // parameters; array index p: 1 = asinh_nueeff, 2 = f14 (0 unused). Follows the
    // derivation above. Computed in double: lower_sinsq2thee can span many decades.
    struct Mix {
        float sinsq2thee = 0, sinsq2thmue = 0, Um4sq = 0;
        float d_sinsq2thee[3] = {}, d_sinsq2thmue[3] = {}, d_Um4sq[3] = {};
    };
    auto mix = [](const PROsineModel &m, const Eigen::VectorXf &phys) {
        const double amp_ratio = m.option(0), amp_linthresh = m.option(1);
        const double asinh_nueeff = phys(1);
        const double f14 = std::clamp((double)phys(2), 0.0, 1.0);
        const double nueeff_amp = amp_linthresh * std::sinh(asinh_nueeff);
        const double d_amp_d_asinh = amp_linthresh * std::cosh(asinh_nueeff);
        const bool amp_positive = nueeff_amp > 0;
        Mix r;

        // Where the line of constant nueeff_amp enters the triangle (0 at nueeff_amp = 0),
        // floored at kFloorSinsq2thee so the log map is defined everywhere.
        const double min_sinsq2thee = std::min(1.0, amp_positive ? nueeff_amp / (amp_ratio - 1.0)
                                                                 : -nueeff_amp);
        const bool floor_active = min_sinsq2thee < kFloorSinsq2thee;
        const double lower_sinsq2thee = floor_active ? kFloorSinsq2thee : min_sinsq2thee;
        const double log_lower_sinsq2thee = std::log(lower_sinsq2thee);   // <= 0
        const double sinsq2thee = std::exp((1.0 - f14) * log_lower_sinsq2thee);
        // The definition nueeff_amp = amp_ratio * sinsq2thmue - sinsq2thee, solved for
        // sinsq2thmue. (Rounding can make it a hair below 0 at the lower end of the
        // segment when nueeff_amp < 0; it is clamped to [0, sinsq2thee] below.)
        const double sinsq2thmue = (nueeff_amp + sinsq2thee) / amp_ratio;
        // Unfloored, lower_sinsq2thee is proportional to |nueeff_amp| on both sides, so
        // d(log_lower_sinsq2thee)/d(nueeff_amp) = 1/nueeff_amp; floored, it is constant.
        const double d_log_lower_d_amp = floor_active ? 0.0 : 1.0 / nueeff_amp;
        const double d_sinsq2thee_d_amp = (1.0 - f14) * sinsq2thee * d_log_lower_d_amp;
        const double d_sinsq2thee_d_f14 = -log_lower_sinsq2thee * sinsq2thee;
        const double d_sinsq2thmue_d_amp = (1.0 + d_sinsq2thee_d_amp) / amp_ratio;
        const double d_sinsq2thmue_d_f14 = d_sinsq2thee_d_f14 / amp_ratio;

        // |U_mu4|^2 = sinsq2thmue * Um4sq_per_sinsq2thmue, where
        // Um4sq_per_sinsq2thmue = 1/(4|U_e4|^2) = (1 + cos2th14) / (2 sinsq2thee).
        const double cos2th14 = std::sqrt(std::max(0.0, 1.0 - sinsq2thee));
        const double Um4sq_per_sinsq2thmue = (1.0 + cos2th14) / (2.0 * sinsq2thee);
        const double Um4sq = sinsq2thmue * Um4sq_per_sinsq2thmue;
        // d(Um4sq_per_sinsq2thmue)/d(sinsq2thee); the 1/cos2th14 piece is dropped at
        // sinsq2thee = 1, where it diverges.
        const double d_Um4sq_per_d_sinsq2thee =
            -((cos2th14 > 0.0 ? sinsq2thee / cos2th14 : 0.0) + 2.0 * (1.0 + cos2th14))
            / (4.0 * sinsq2thee * sinsq2thee);

        const double d_sinsq2thee[3]  = {0.0, d_sinsq2thee_d_amp * d_amp_d_asinh, d_sinsq2thee_d_f14};
        const double d_sinsq2thmue[3] = {0.0, d_sinsq2thmue_d_amp * d_amp_d_asinh, d_sinsq2thmue_d_f14};
        r.sinsq2thee  = (float)sinsq2thee;
        r.sinsq2thmue = (float)std::clamp(sinsq2thmue, 0.0, sinsq2thee);
        r.Um4sq       = (float)std::clamp(Um4sq, 0.0, 1.0);
        for(int p = 1; p <= 2; ++p) {
            r.d_sinsq2thee[p]  = (float)d_sinsq2thee[p];
            r.d_sinsq2thmue[p] = (float)d_sinsq2thmue[p];
            r.d_Um4sq[p] = (float)(Um4sq_per_sinsq2thmue * d_sinsq2thmue[p]
                                   + sinsq2thmue * d_Um4sq_per_d_sinsq2thee * d_sinsq2thee[p]);
        }
        return r;
    };
    r.amps = [mix](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        const Mix w = mix(m, phys);
        a.dmsq = m.maybe_convert_log("dmsq", phys(0));
        a.A[1] = 4.0f * w.Um4sq * (1.0f - w.Um4sq);       // sin^2 2theta_mumu
        a.A[2] = w.sinsq2thmue;                           // sin^2 2theta_mue
        a.A[3] = w.sinsq2thee;                            // sin^2 2theta_ee
    };
    r.jacs = [mix](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        const Mix w = mix(m, phys);
        const float dmsq = m.maybe_convert_log("dmsq", phys(0));
        j.dmsq = dmsq;
        j.ddm = LN10 * dmsq;
        j.Cdm[1] = -4.0f * w.Um4sq * (1.0f - w.Um4sq);
        j.Cdm[2] = w.sinsq2thmue;
        j.Cdm[3] = -w.sinsq2thee;
        for(int p = 1; p <= 2; ++p) {
            j.pre[p][1] = -4.0f * (1.0f - 2.0f * w.Um4sq) * w.d_Um4sq[p];
            j.pre[p][2] = w.d_sinsq2thmue[p];
            j.pre[p][3] = -w.d_sinsq2thee[p];
            for(int c = 1; c <= 3; ++c) j.post[p][c] = 1.0f;
        }
    };
    return r;
}

/// SBL_2flav_nudis_NC (legacy NCdisapp): independent phenomenological NC-deficit
/// amplitudes for nu_mu and nu_e.
/// No joint unitarity constraint links the two amplitudes — intended for
/// limit-setting, not as an exact 3+1 sub-model.
SineModelRecipe make_ncdisapp() {
    SineModelRecipe r;
    r.tag = "SBL_2flav_nudis_NC";
    r.params = {
        {"dmsq", "#Deltam^{2}", "eV^{2}", true, -2.0f, 2.0f, -2.0f},
        {"sinsq2thms", "sin^{2}2#theta_{#mus}", "", true, -kInf, 0.0f, -10.0f},
        {"sinsq2thes", "sin^{2}2#theta_{es}", "", true, -kInf, 0.0f, -10.0f},
    };
    r.channels = {{"null", ProbForm::Null}, {"mus", ProbForm::Disappearance},
                  {"es", ProbForm::Disappearance}};
    r.grad_entries = {{1, 1}, {2, 2}};
    r.grad_style = GradStyle::HoistedPhase;
    r.amps = [](const PROsineModel &m, const Eigen::VectorXf &phys, SineAmps &a) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float sms = m.maybe_convert_log("sinsq2thms", phys(1));
        float ses = m.maybe_convert_log("sinsq2thes", phys(2));
        if(sms > 1) sms = 1;
        if(sms < 0) sms = 0;
        if(ses > 1) ses = 1;
        if(ses < 0) ses = 0;
        a.dmsq = dmsq;
        a.A[1] = sms;
        a.A[2] = ses;
    };
    r.jacs = [](const PROsineModel &m, const Eigen::VectorXf &phys, SineJacs &j) {
        float dmsq = m.maybe_convert_log("dmsq", phys(0));
        float sms = m.maybe_convert_log("sinsq2thms", phys(1));
        float ses = m.maybe_convert_log("sinsq2thes", phys(2));
        float ddm  = m.is_log10[0] ? LN10 * dmsq : 1.0f;
        float dsms = m.is_log10[1] ? LN10 * sms : 1.0f;
        float dses = m.is_log10[2] ? LN10 * ses : 1.0f;
        if(sms > 1) { sms = 1; dsms = 0; }
        if(sms < 0) { sms = 0; dsms = 0; }
        if(ses > 1) { ses = 1; dses = 0; }
        if(ses < 0) { ses = 0; dses = 0; }
        j.dmsq = dmsq;
        j.ddm = ddm;
        j.Cdm[1] = -sms;
        j.Cdm[2] = -ses;
        j.pre[1][1] = -1.0f; j.post[1][1] = dsms;
        j.pre[2][2] = -1.0f; j.post[2][2] = dses;
    };
    return r;
}

}  // namespace

const SineModelRecipe *find_sine_recipe(const std::string &tag) {
    static const std::map<std::string, SineModelRecipe> registry = [] {
        std::map<std::string, SineModelRecipe> reg;
        auto add = [&reg](SineModelRecipe rec) {
            std::string t = rec.tag;
            reg.emplace(std::move(t), std::move(rec));
        };
        add(make_twoflav("SBL_2flav_numudis", "sinsq2thmm", "sin^{2}2#theta_{#mu#mu}", "mumu",
                         ProbForm::Disappearance, -kInf));
        add(make_twoflav("SBL_2flav_nueapp", "sinsq2thme", "sin^{2}2#theta_{#mue}", "mue",
                         ProbForm::Appearance, -10.0f));
        add(make_twoflav("SBL_2flav_nuedis", "sinsq2thee", "sin^{2}2#theta_{ee}", "ee",
                         ProbForm::Disappearance, -kInf));
        add(make_twoflav("SBL_2flav_numudis_NC", "sinsq2thms", "sin^{2}2#theta_{#mus}", "mus",
                         ProbForm::Disappearance, -kInf));
        add(make_ncdisapp());
        add(make_3p1(false));
        add(make_3p1_angles(false));
        add(make_3p1_3A(false));
        add(make_3p1_3B(false));
        add(make_3p1_3C(false));
        add(make_3p1_nueeff());
        add(make_3p1(true));
        add(make_3p1_angles(true));
        add(make_3p1_3A(true));
        add(make_3p1_3B(true));
        add(make_3p1_3C(true));
        return reg;
    }();
    auto it = registry.find(tag);
    return it == registry.end() ? nullptr : &it->second;
}

}
