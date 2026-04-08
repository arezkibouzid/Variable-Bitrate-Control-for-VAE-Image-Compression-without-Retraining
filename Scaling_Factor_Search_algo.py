def find_matched_scale(
    model,
    x,
    target_bpp,
    h,
    w,
    G=5,
    N_r=4,
    N_f=100,
    tol=1e-3,
    s_min=0.1,
    s_max=1.0,
    delta_0=0.2,
    epsilon=1e-4
):
    """
    Scaling Factor Search consistent with Algorithm 1 (paper version)

    Returns:
        s_star: matched scaling factor
        final_bpp: achieved bitrate
    """

    # === Initialization === #
    s_list = np.linspace(s_min, s_max, G)
    s_prev = None
    s_est = None

    # === Coarse Search === #
    for r in range(1, N_r + 1):

        # Evaluate all candidates
        R_list = []
        for s in s_list:
            bpp, _ = get_bpp_and_active_pct(model, x, h, w, scale=s)
            R_list.append(bpp)
        R_list = np.array(R_list)

        # Sort for stable fitting
        sort_idx = np.argsort(R_list)
        R_sorted = R_list[sort_idx]
        s_sorted = s_list[sort_idx]

        # Adjust target if outside achievable range
        R_target_fit = min(target_bpp, np.max(R_sorted))

        # === Curve fitting === #
        try:
            popt, _ = curve_fit(exp_func, R_sorted, s_sorted, maxfev=1000)
            s_est = exp_func(R_target_fit, *popt)
        except:
            # Fallback: previous estimate or midpoint
            if s_prev is not None:
                s_est = s_prev
            else:
                s_est = np.mean(s_list)

        # Clip to valid range
        s_est = np.clip(s_est, s_min, s_max)

        # === Early stopping (coarse stage) === #
        bpp_est, _ = get_bpp_and_active_pct(model, x, h, w, scale=s_est)
        if abs(bpp_est - target_bpp) <= tol:
            return s_est, bpp_est

        # === Update search interval === #
        delta_r = delta_0 / r
        l = max(s_min, s_est * (1 - delta_r))
        u = min(s_max, s_est * (1 + delta_r))

        s_list = np.linspace(l, u, G)
        s_prev = s_est

    # === Fine Search (Local Refinement) === #
    s_star = s_est

    for k in range(N_f):
        current_bpp, _ = get_bpp_and_active_pct(model, x, h, w, scale=s_star)

        # Stopping criterion
        if abs(current_bpp - target_bpp) <= tol:
            return s_star, current_bpp

        # Monotonic assumption: decreasing scale → decreasing rate
        if current_bpp > target_bpp:
            s_star -= epsilon
        else:
            s_star += epsilon  # optional (handles undershoot)

        # Keep within bounds
        s_star = np.clip(s_star, s_min, s_max)

    # Final evaluation after budget exhausted
    final_bpp, _ = get_bpp_and_active_pct(model, x, h, w, scale=s_star)
    return s_star, final_bpp
