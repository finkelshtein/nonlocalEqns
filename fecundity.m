% Large Systematic Test - MATLAB Version
% Tests comparison principle for many combinations of kernels and initial conditions

clear; close all; clc;

fprintf('======================================================================\n');
fprintf('LARGE SYSTEMATIC TEST\n');
fprintf('======================================================================\n');

%% Kernel functions
a_func = @(x, p, q, r) p * exp(-q * abs(x).^r);
phi_func = @(x, p1, q1, r1) p1 * exp(-q1 * abs(x).^r1);
u_func = @(x, p_u, q_u, r_u) p_u * exp(-q_u * abs(x).^r_u);

%% FFT-based convolution
function result = convolve_fft(kernel_vals, func_vals, dx)
    kernel_fft = fft(ifftshift(kernel_vals));
    func_fft = fft(ifftshift(func_vals));
    conv_fft = kernel_fft .* func_fft;
    result = fftshift(real(ifft(conv_fft))) * dx;
end

%% Right-hand side of PDE
function dudt = rhs(u, a_vals, phi_vals, m, dx)
    phi_conv_u = convolve_fft(phi_vals, u, dx);
    G_u = u .* exp(-phi_conv_u);
    a_conv_Gu = convolve_fft(a_vals, G_u, dx);
    dudt = -m * u + a_conv_Gu;
end

%% RK4 time stepping
function u_new = rk4_step(u, a_vals, phi_vals, m, dx, dt)
    k1 = rhs(u, a_vals, phi_vals, m, dx);
    k2 = rhs(u + 0.5*dt*k1, a_vals, phi_vals, m, dx);
    k3 = rhs(u + 0.5*dt*k2, a_vals, phi_vals, m, dx);
    k4 = rhs(u + dt*k3, a_vals, phi_vals, m, dx);
    u_new = u + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4);
end

%% Define spatial grid (fixed for all tests)
domain_size = 50;
N = 1024;
x_grid = linspace(-domain_size, domain_size, N);
dx = x_grid(2) - x_grid(1);

fprintf('Domain: [%.1f, %.1f], Grid points: %d\n', -domain_size, domain_size, N);

%% Test ranges for kernels a and phi
% a(x) parameters
a_p_range = [1.0];
a_q_range = [0.05, 0.1, 0.15, 0.2];
a_r_range = [1.5, 2.0, 2.5];

% phi(x) parameters
phi_p_range = [1.0];
phi_q_range = [0.03, 0.05, 0.08, 0.1];
phi_r_range = [1.5, 2.0, 2.5];

% Initial condition parameters
p_u_fraction = linspace(0.4, 0.9, 5);  % u = p_u_fraction * theta
p_v_fraction = linspace(0.2, 0.6, 5);  % v = p_v_fraction * theta
q_init_range = [0.1, 0.2, 0.4];
r_init_range = [1.5, 2.0, 2.5];

%% Time evolution parameters
dt = 0.01;
max_time = 15.0;
check_interval = 0.5;
inactive_fraction_limit = 0.10;
tolerance = 1e-10;

%% Count total tests
n_kernel_combos = length(a_p_range) * length(a_q_range) * length(a_r_range) * ...
                  length(phi_p_range) * length(phi_q_range) * length(phi_r_range);
n_init_combos = length(p_u_fraction) * length(p_v_fraction) * ...
                length(q_init_range) * length(r_init_range);

fprintf('\nKernel combinations: %d\n', n_kernel_combos);
fprintf('Initial condition combinations per kernel: %d\n', n_init_combos);
fprintf('Maximum total tests: %d\n\n', n_kernel_combos * n_init_combos);

%% Initialize counters
test_count = 0;
fail_count = 0;
n_steps_per_check = round(check_interval / dt);
max_checks = round(max_time / check_interval);

%% Main test loop
fprintf('Starting tests...\n\n');

for a_p = a_p_range
    for a_q = a_q_range
        for a_r = a_r_range
            for phi_p = phi_p_range
                for phi_q = phi_q_range
                    for phi_r = phi_r_range
                        
                        % Compute kappa and beta for current kernels
                        kappa = integral(@(x) a_func(x, a_p, a_q, a_r), -100, 100);
                        beta = integral(@(x) phi_func(x, phi_p, phi_q, phi_r), -100, 100);
                        
                        % Choose m such that beta*theta < 1
                        m = kappa / exp(1) + 0.4 * (kappa - kappa/exp(1));
                        theta = (1/beta) * log(kappa/m);
                        beta_theta = beta * theta;
                        
                        % Skip if beta*theta >= 1
                        if beta_theta >= 1
                            continue;
                        end
                        
                        % Compute kernel values on grid
                        a_vals = a_func(x_grid, a_p, a_q, a_r);
                        phi_vals = phi_func(x_grid, phi_p, phi_q, phi_r);
                        
                        small_threshold = 0.01 * theta;
                        
                        % Test different initial conditions
                        for p_u_frac = p_u_fraction
                            for p_v_frac = p_v_fraction
                                
                                % Skip if v >= u
                                if p_v_frac >= p_u_frac
                                    continue;
                                end
                                
                                for q_init = q_init_range
                                    for r_init = r_init_range
                                        
                                        test_count = test_count + 1;
                                        
                                        % Create initial conditions
                                        p_u = p_u_frac * theta;
                                        p_v = p_v_frac * theta;
                                        u_init = u_func(x_grid, p_u, q_init, r_init);
                                        v_init = u_func(x_grid, p_v, q_init, r_init);
                                        
                                        % Verify v < u
                                        if ~all(u_init >= v_init)
                                            continue;
                                        end
                                        
                                        % Time evolution
                                        u_sol = u_init;
                                        v_sol = v_init;
                                        
                                        t = 0;
                                        comparison_failed = false;
                                        fail_time = 0;
                                        min_diff_at_fail = 0;
                                        
                                        for check = 1:max_checks
                                            % Evolve
                                            for step = 1:n_steps_per_check
                                                u_sol = rk4_step(u_sol, a_vals, phi_vals, m, dx, dt);
                                                v_sol = rk4_step(v_sol, a_vals, phi_vals, m, dx, dt);
                                            end
                                            
                                            t = t + check_interval;
                                            
                                            % Check stopping criterion
                                            u_inactive = sum(u_sol < small_threshold);
                                            u_inactive_fraction = u_inactive / length(u_sol);
                                            
                                            if u_inactive_fraction < inactive_fraction_limit
                                                break;
                                            end
                                            
                                            % Check comparison v <= u
                                            diff_vu = u_sol - v_sol;
                                            
                                            if any(diff_vu < -tolerance)
                                                comparison_failed = true;
                                                fail_time = t;
                                                min_diff_at_fail = min(diff_vu);
                                                break;
                                            end
                                        end
                                        
                                        if comparison_failed
                                            fail_count = fail_count + 1;
                                            fprintf('\n*** COMPARISON FAILS ***\n');
                                            fprintf('  Test #%d\n', test_count);
                                            fprintf('  Kernels: a(p=%.2f,q=%.2f,r=%.2f), phi(p=%.2f,q=%.2f,r=%.2f)\n', ...
                                                    a_p, a_q, a_r, phi_p, phi_q, phi_r);
                                            fprintf('  kappa=%.4f, beta=%.4f, m=%.4f, theta=%.4f\n', ...
                                                    kappa, beta, m, theta);
                                            fprintf('  beta*theta = %.4f\n', beta_theta);
                                            fprintf('  Initial: p_u/theta=%.2f, p_v/theta=%.2f, q=%.2f, r=%.2f\n', ...
                                                    p_u_frac, p_v_frac, q_init, r_init);
                                            fprintf('  Failure at t = %.2f\n', fail_time);
                                            fprintf('  min(u - v) = %.6e\n', min_diff_at_fail);
                                        end
                                        
                                        % Progress indicator
                                        if mod(test_count, 50) == 0
                                            fprintf('Progress: %d tests completed, %d failures\n', ...
                                                    test_count, fail_count);
                                        end
                                        
                                    end
                                end
                            end
                        end
                        
                    end
                end
            end
        end
    end
end

%% Summary
fprintf('\n======================================================================\n');
fprintf('SUMMARY\n');
fprintf('======================================================================\n');
fprintf('Total tests: %d\n', test_count);
fprintf('Failures (v > u): %d\n', fail_count);
fprintf('Success rate: %.2f%%\n', 100*(test_count - fail_count)/test_count);

if fail_count == 0
    fprintf('\n✓ ALL TESTS PASSED!\n');
    fprintf('  The comparison v ≤ u holds throughout evolution\n');
    fprintf('  for all tested kernel and initial condition combinations\n');
    fprintf('  when β·θ < 1\n');
else
    fprintf('\n✗ SOME TESTS FAILED\n');
    fprintf('  The comparison v ≤ u does not always hold\n');
    fprintf('  even when β·θ < 1\n');
end

fprintf('\nTest completed!\n');
