function matpower_dispatch(matpower_dir, work_dir, names)
%MATPOWER_DISPATCH  AC OPF of island cases in MATPOWER, for constrained_dispatch.py.
%   MATPOWER_DISPATCH(MATPOWER_DIR, WORK_DIR, NAMES) loads each case NAMES{k}
%   from WORK_DIR and solves it with MATPOWER's MIPS and then with fmincon,
%   each from MATPOWER's default starting point and at the tightest of
%   VIOLATIONS it converges at. Every solver that converges writes
%   NAMES{k}_<solver>.mat to WORK_DIR with the solved bus, gen and branch
%   tables. Nothing here decides validity: constrained_dispatch.py checks each
%   result independently before accepting it.
%
%   MATPOWER is added to the path for this MATLAB session only.

    here = pwd;
    cleanup = onCleanup(@() cd(here));
    cd(matpower_dir);
    install_matpower(1, 0, 0);
    cd(work_dir);
    version = mpver;
    solvers = {'MIPS', 'FMINCON'};
    violations = [1e-8, 1e-7, 1e-6];
    for k = 1:numel(names)
        mpc = loadcase(names{k});
        for s = 1:numel(solvers)
            converged = false;
            for violation = violations
                opt = mpoption('verbose', 0, 'out.all', 0, ...
                    'opf.ac.solver', solvers{s}, 'opf.violation', violation);
                try
                    r = runopf(mpc, opt);
                catch err
                    fprintf('%s %s error: %s\n', names{k}, solvers{s}, err.message);
                    break
                end
                if r.success
                    bus = r.bus; gen = r.gen; branch = r.branch; f = r.f;
                    solver = solvers{s};
                    save(sprintf('%s_%s.mat', names{k}, lower(solvers{s})), ...
                        'bus', 'gen', 'branch', 'f', 'violation', 'solver', ...
                        'version', '-v7');
                    converged = true;
                    break
                end
            end
            fprintf('%s %s converged=%d\n', names{k}, solvers{s}, converged);
        end
    end
end
