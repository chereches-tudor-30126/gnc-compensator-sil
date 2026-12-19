%% build_and_verify_hybrid_sil.m
% Programmatically builds Simulink model `hybrid_loop_ts2_5.slx` implementing:
%   Step r(t) -> Sum -> Discrete K(z) [Te = 0.1 s] -> ZOH -> Continuous Plant G(s) -> y(t)
% Solves continuous dynamics with fixed-step RK4 (ode4, dt = 0.001 s) and verifies
% numerical parity (< 1e-4 max absolute error) against C++ SIL CSV output.

function build_and_verify_hybrid_sil(cpp_csv_path)
    if nargin < 1 || isempty(cpp_csv_path)
        script_dir = fileparts(mfilename('fullpath'));
        repo_root = fileparts(fileparts(script_dir));
        cpp_csv_path = fullfile(repo_root, 'build', 'sil_out', 'sil_step_comparison.csv');
    else
        script_dir = fileparts(mfilename('fullpath'));
    end

    slx_dir = script_dir;
    model_name = 'hybrid_loop_ts2_5';
    slx_path = fullfile(slx_dir, [model_name '.slx']);

    % Synthesize lead compensator and ZOH discrete controller (Te = 0.1 s)
    G = tf(5, [1, 2, 1, 0]);
    wt = 1.0;
    alpha = (1 + sind(45)) / (1 - sind(45));
    T1 = sqrt(alpha) / wt;
    T2 = 1 / (wt * sqrt(alpha));
    kc = 1 / (sqrt(alpha) * abs(evalfr(G, 1j * wt)));
    K = tf(kc * [T1, 1], [T2, 1]);

    Te = 0.1;
    dt = 0.001;
    Tsim = 15.0;
    K_zoh = c2d(K, Te, 'zoh');
    [num_k, den_k] = tfdata(K_zoh, 'v');

    % Cleanly rebuild Simulink model
    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    if isfile(slx_path)
        delete(slx_path);
    end

    new_system(model_name);

    % Configure fixed-step RK4 (ode4) at dt = 0.001 s
    set_param(model_name, ...
        'SolverType', 'Fixed-step', ...
        'Solver', 'ode4', ...
        'FixedStep', num2str(dt), ...
        'StartTime', '0.0', ...
        'StopTime', num2str(Tsim), ...
        'SaveTime', 'on', ...
        'TimeSaveName', 'tout', ...
        'SaveOutput', 'on', ...
        'OutputSaveName', 'yout', ...
        'SaveFormat', 'Array');

    % Add blocks
    add_block('simulink/Sources/Step', [model_name '/Reference'], ...
        'Position', [40, 100, 70, 130], 'Time', '0', 'Before', '0', 'After', '1');
    add_block('simulink/Math Operations/Sum', [model_name '/ErrorSum'], ...
        'Position', [130, 105, 150, 125], 'Inputs', '|+-');
    add_block('simulink/Discrete/Discrete Transfer Fcn', [model_name '/Controller_Kz'], ...
        'Position', [210, 95, 310, 135], ...
        'Numerator', mat2str(num_k, 16), ...
        'Denominator', mat2str(den_k, 16), ...
        'SampleTime', num2str(Te));
    add_block('simulink/Discrete/Zero-Order Hold', [model_name '/ZOH'], ...
        'Position', [360, 100, 395, 130], 'SampleTime', num2str(Te));
    add_block('simulink/Continuous/Transfer Fcn', [model_name '/Plant_Gs'], ...
        'Position', [445, 95, 545, 135], ...
        'Numerator', '[5]', 'Denominator', '[1 2 1 0]');
    add_block('simulink/Sinks/Out1', [model_name '/y_out'], ...
        'Position', [620, 108, 650, 122]);

    % Connect signals
    add_line(model_name, 'Reference/1', 'ErrorSum/1');
    add_line(model_name, 'ErrorSum/1', 'Controller_Kz/1');
    add_line(model_name, 'Controller_Kz/1', 'ZOH/1');
    add_line(model_name, 'ZOH/1', 'Plant_Gs/1');
    add_line(model_name, 'Plant_Gs/1', 'y_out/1');
    add_line(model_name, 'Plant_Gs/1', 'ErrorSum/2', 'autorouting', 'on');

    save_system(model_name, slx_path);
    fprintf('Saved Simulink model: %s\n', slx_path);

    % Run Simulink simulation
    simOut = sim(model_name);
    t_sl = double(simOut.tout);
    y_sl_raw = simOut.yout;
    if isa(y_sl_raw, 'Simulink.SimulationData.Dataset')
        y_sl = double(y_sl_raw{1}.Values.Data);
    else
        y_sl = double(y_sl_raw);
    end

    % Compare against C++ SIL CSV (y_zoh column)
    if isfile(cpp_csv_path)
        tbl = readtable(cpp_csv_path);
        y_sl_interp = interp1(t_sl, y_sl, tbl.t, 'linear');
        max_err = max(abs(y_sl_interp - tbl.y_zoh));
        rmse = sqrt(mean((y_sl_interp - tbl.y_zoh).^2));
        fprintf('[Simulink Parity] Max |y_simulink - y_cpp_zoh| = %.3e, RMSE = %.3e\n', max_err, rmse);
        assert(max_err < 1e-4, sprintf('Simulink vs C++ SIL parity exceeded 1e-4: %.3e', max_err));
    else
        fprintf('[Simulink Parity] C++ CSV not found at %s (skipping CSV comparison).\n', cpp_csv_path);
    end

    close_system(model_name, 0);
end
