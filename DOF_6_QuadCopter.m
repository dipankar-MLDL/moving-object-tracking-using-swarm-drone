%% =========================================================================
%  3-UAV DECENTRALIZED PURSUIT, MULTIMODAL GATING & 3D LiDAR MAPPING
%  19-Dimensional Continuous-Time State Model (MATLAB)
%
%  State Vector per Drone (19x1):
%      x(1:3)   = [x; y; z]            (Inertial Position, m)
%      x(4:6)   = [vx; vy; vz]         (Inertial Velocity, m/s)
%      x(7:9)   = [ax; ay; az]         (Filtered Linear Accel. Plant State, m/s^2)
%      x(10:12) = [phi; theta; psi]    (ZYX Euler Angles, rad)
%      x(13:15) = [p; q; r]            (Body Angular Rates, rad/s)
%      x(16:19) = [w1; w2; w3; w4]     (4 Rotor Dynamic Speeds, rad/s)
%
%  Key Architecture Notes / Modeling Assumptions:
%    - Filtered-Acceleration Plant: x(7:9) introduces a 20 ms first-order
%      lag (tau_a) between net thrust/drag acceleration and velocity.
%    - Multi-Agent & Obstacle 2nd-Order ECBF Projection: Uses a soft
%      quintic APF for smooth steering plus an iterative half-space
%      projection (POCS) enforcing relative-degree-2 ECBF inequalities
%      across all nearby obstacles and peer drones (with exact thrust-vector
%      attitude mapping; not a full QP solver with actuator-lag HOCBFs).
%    - Altitude-Staggered Formation: Drones track [0.0, +0.50, -0.50] m
%      vertical offsets relative to the estimated target altitude.
%    - Oracle Obstacle Geometry vs. Online Mapping: Waypoint deflection and
%      avoidance currently query ground-truth sphere geometry
%      (`obstacle_spheres`), decoupled from the online voxel map.
%    - Target Perception vs. LiDAR Sensor: Target/decoy detections use global
%      omnidirectional line-of-sight (sphere-occlusion only); `sensor` FOV and
%      max_range apply strictly to the onboard 3D LiDAR mapper.
%    - Reproducible Noise Streams: LiDAR noise uses an isolated `RandStream`
%      so raycasting changes never shift target/decoy measurement noise.
%    - Turn-Rate Estimation: CT-EKF angular rate assumes an origin-centered
%      target orbit, and vertical target acceleration ddr_des(3) = 0.
%    - Requirements: MATLAB R2018b+ + Control System Toolbox.
% =========================================================================
% Bhai sach bataun toh is 19-state simulation ne raaton ki neend uda di thi...
% Har baar lagta tha ho gaya, fir koi ek drone seedha sphere ya dost se bhid jata tha.
clear; clc; close all;

%% 1. Drone Physical Constants & Actuator Dynamics
% Yahan se asli physics shuru hoti hai — ek bhi galat sign matlab drone zameen ke andar
g = 9.81;                  % Gravity (m/s^2)
m = 1.20;                  % Mass (kg)
l = 0.225;                 % Arm length (m)

Ixx = 1.05e-2; Iyy = 1.05e-2; Izz = 1.75e-2;
I    = diag([Ixx, Iyy, Izz]);
invI = diag([1/Ixx, 1/Iyy, 1/Izz]);

Ax = 0.12; Ay = 0.12; Az = 0.18;
kt = 3.40e-5; kd = 1.20e-6;
omega_min = 150; omega_max = 1350;
tau_m = 0.035;             % Motor electromechanical time constant (s)
tau_a = 0.020;             % Filtered-acceleration plant time constant (s)

% X-configuration quadcopter ka mixer matrix — motor speed se thrust aur torques nikalta hai
% Iske roll/pitch signs check karte karte chai thandi ho gayi thi 4 baar
arm_d = l / sqrt(2);
M_alloc = [ ...
     kt,        kt,        kt,        kt;
    -arm_d*kt,  arm_d*kt,  arm_d*kt, -arm_d*kt;
     arm_d*kt, -arm_d*kt,  arm_d*kt, -arm_d*kt;
    -kd,       -kd,        kd,        kd
];

%% 2. Trim Hover & LQR Attitude Gains
% Hover thrust = wazan ke barabar, warna drone start hote hi gir jayega ya rocket ban jayega
U1_hover    = m * g;
omega_hover = sqrt(U1_hover / (4 * kt));

sys_roll  = ss([0, 1; 0, 0], [0; 1/Ixx], eye(2), zeros(2, 1));
sys_pitch = ss([0, 1; 0, 0], [0; 1/Iyy], eye(2), zeros(2, 1));
sys_yaw   = ss([0, 1; 0, 0], [0; 1/Izz], eye(2), zeros(2, 1));

% Q aur R itni baar tune kiye ki ab sapne mein bhi diagonal matrices dikhti hain
Q_att   = diag([240, 24]);
R_att   = 0.05;
K_phi   = lqr(sys_roll.A,  sys_roll.B,  Q_att, R_att);
K_theta = lqr(sys_pitch.A, sys_pitch.B, Q_att, R_att);
K_psi   = lqr(sys_yaw.A,   sys_yaw.B,   diag([85, 8.5]), R_att);

%% 3. Simulation Setup, Safety Thresholds & Scenario Parameters
sim_time = 24.0;
dt       = 0.02;           % 50 Hz control loop
t_eval   = 0:dt:sim_time;
N        = length(t_eval);

% 0.40 m ka strict safety floor — isse neeche gaya toh matlab seedha collision ka dar
d_safe            = 5.0;   % Nominal chord standoff distance to target (m)
r_drone_body      = 0.25;  % Drone bounding radius (m)
clearance_floor_m = 0.40;  % Shared obstacle & inter-drone clearance target (m)

% Target Flight Parameters (Maneuvering Target)
% Ye target aram se nahi chalta: break turn, dive, aur afterburner sprint sab maarta hai
target_p.R_base  = 4.2;
target_p.w_base  = 0.45;
target_p.z_base  = 5.8;
target_p.t_break = 5.5;
target_p.t_dive  = 11.5;
target_p.t_burn  = 17.5;

% Spherical Obstacles [cx, cy, cz, radius] (oracle geometry for avoidance)
% In chaar golon (spheres) ne zindagi aasan nahi rakhi — har run mein inse bachana pada
obstacle_spheres = [ ...
    -2.8,  1.8, 5.8, 0.95;
     2.2, -1.8, 6.0, 0.80;
     0.2,  3.5, 5.2, 0.60;
    -1.5, -2.5, 4.8, 0.85
];

base_station_pos = [0.0; 0.0; 0.0];

% Onboard 3D LiDAR Mapper Parameters
sensor.max_range = 6.0;
sensor.fov_az    = deg2rad(100);
sensor.fov_el    = deg2rad(60);

sigma_target_meas = 0.12;

Kp_pos = [6.2; 6.2; 9.5];
Kd_pos = [5.5; 5.5; 7.2];

%% 4. Target & Decoy Multimodal Profiles
% Asli target ko do nakli decoys se alag pehchanna hai — RF frequency + IR heat signature se
sig_target.f_rf     = 9.45;
sig_target.ir_temp  = 720.0;
sig_target.sigma_rf = 0.20;
sig_target.sigma_ir = 60.0;

sig_decoy1.f_rf    = 3.10;
sig_decoy1.ir_temp = 380.0;

sig_decoy2.f_rf    = 14.20;
sig_decoy2.ir_temp = 1150.0;

drone_spread_angles = [ ...
     deg2rad(0);     % Drone 1: Rear Center
     deg2rad(35);    % Drone 2: Starboard
    -deg2rad(35)     % Drone 3: Port
];

% Same height pe sab ek dusre ko thok rahe the t=11.6 s pe!
% Isliye altitude stagger ki — upar neeche alag level pe rakho toh shanti rehti hai
drone_z_offsets = [ ...
     0.00;           % Drone 1: Co-altitude
     0.50;           % Drone 2: +0.50 m
    -0.50            % Drone 3: -0.50 m
];

%% 5. Observer & Mesh Network Initialization
num_drones = 3;
[r_j0, dr_j0, ~, ~, ~, ~, psi_0, ~] = get_dynamic_target_kinematics(0, d_safe, target_p);

% Har drone ka apna alag EKF dimaag — koi ek andha ho jaye toh baaki bata denge
x_kf_swarm     = repmat([r_j0; dr_j0], 1, num_drones);
P_est_swarm    = repmat(eye(6) * 0.05, 1, 1, num_drones);
omega_turn_mem = repmat(target_p.w_base, 1, num_drones);

x_kf_base  = [r_j0; dr_j0];
P_est_base = eye(6) * 0.05;

Q_kf = blkdiag(eye(3) * 0.01, eye(3) * 0.08);
R_kf = eye(3) * (sigma_target_meas^2);
H_kf = [eye(3), zeros(3)];

comm_range_max = 16.0;

%% 6. Collision-Free Spawn Initialization
% Agar spawn hi sphere ke andar ho gaya toh simulation shuru hone se pehle hi khatam
x_drones = zeros(19, N, num_drones);
th_0     = atan2(r_j0(2), r_j0(1));

for id = 1:num_drones
    d_th_standoff = 2 * asin(min(d_safe / (2 * target_p.R_base), 0.95)) - drone_spread_angles(id);
    th_slot0      = th_0 - d_th_standoff;

    R_spawn = target_p.R_base;
    p_init  = [R_spawn * cos(th_slot0); ...
               R_spawn * sin(th_slot0); ...
               target_p.z_base + drone_z_offsets(id)];
    v_init  = dr_j0;

    % Enforce initial obstacle clearance > 0.80 m
    % Spawn ke time hi safety dhakka deke bahar rakho aur inward velocity hata do
    for s_idx = 1:size(obstacle_spheres, 1)
        sph_c = obstacle_spheres(s_idx, 1:3)';
        sph_r = obstacle_spheres(s_idx, 4) + r_drone_body + 0.80;
        vec   = p_init - sph_c;
        if norm(vec) < sph_r
            n_obs  = safe_unit_vec(vec, [1; 0; 0]);
            p_init = sph_c + sph_r * n_obs;
            if dot(v_init, n_obs) < 0
                v_init = v_init - dot(v_init, n_obs) * n_obs;
            end
        end
    end

    x_drones(:, 1, id) = [ ...
        p_init;                     % 1:3   Position
        v_init;                     % 4:6   Velocity
        zeros(3, 1);                % 7:9   Filtered Linear Acceleration
        0; 0; psi_0;                % 10:12 Euler Angles
        zeros(3, 1);                % 13:15 Body Angular Rates
        repmat(omega_hover, 4, 1)   % 16:19 Rotor Speeds
    ];
end

r_target_true    = zeros(3, N);
r_decoy1_true    = zeros(3, N);
r_decoy2_true    = zeros(3, N);
r_target_est_sw  = zeros(3, N, num_drones);
r_target_est_bs  = zeros(3, N);
sep_drones       = zeros(num_drones, N);
min_clr_drones   = zeros(num_drones, N);
min_inter_drone  = zeros(1, N);
is_drone_blind   = false(num_drones, N);
scanned_pts_hist = cell(N, 1);
new_voxels_hist  = cell(N, 1);

voxel_res      = 0.30;
discovered_map = containers.Map('KeyType', 'char', 'ValueType', 'any');

ode_opts = odeset('RelTol', 1e-4, 'AbsTol', 1e-5);
rng(42);
% LiDAR ka random stream alag rakha hai — pehle ek change se poora target noise hil jata tha!
lidar_rng = RandStream('mt19937ar', 'Seed', 100);  % Isolated from target/decoy RNG

%% 7. Multi-Drone Simulation Loop (19-State Dynamics)
fprintf('Simulating 3-UAV decentralized pursuit (19-state dynamics + ECBF POCS)...\n');
% Asli mehnat wala loop: har 20 ms pe track, fuse, map, aur flight dynamics ek saath

for k = 1:N
    t_k = t_eval(k);

    % 1. Target and Decoy Kinematics
    [r_j_true, ~, ~, ~, ~, ~, ~, ~] = get_dynamic_target_kinematics(t_k, d_safe, target_p);
    r_target_true(:, k) = r_j_true;
    r_decoy1_true(:, k) = [4.5 * cos(0.38*t_k + 0.8); 4.5 * sin(0.38*t_k + 0.8); 5.5 + 0.6*sin(0.4*t_k)];
    r_decoy2_true(:, k) = [3.5 * cos(-0.52*t_k + 2.0); 3.5 * sin(-0.52*t_k + 2.0); 6.2 + 0.5*cos(0.5*t_k)];

    all_drone_pos = squeeze(x_drones(1:3, k, :));
    all_drone_vel = squeeze(x_drones(4:6, k, :));

    % Compute separation and obstacle clearances at step k
    % Har step pe distance naap ke rakhte hain taaki baad mein jhooth na bolna pade
    for id = 1:num_drones
        pos_id = all_drone_pos(:, id);
        sep_drones(id, k) = norm(pos_id - r_j_true);

        clr_vals = zeros(size(obstacle_spheres, 1), 1);
        for s_idx = 1:size(obstacle_spheres, 1)
            dist_c = norm(pos_id - obstacle_spheres(s_idx, 1:3)');
            clr_vals(s_idx) = dist_c - obstacle_spheres(s_idx, 4) - r_drone_body;
        end
        min_clr_drones(id, k) = min(clr_vals);
    end

    min_pair_dist = inf;
    for i = 1:num_drones-1
        for j = i+1:num_drones
            min_pair_dist = min(min_pair_dist, norm(all_drone_pos(:, i) - all_drone_pos(:, j)));
        end
    end
    min_inter_drone(k) = min_pair_dist - 2 * r_drone_body;

    % 2. Global Perception & Multimodal Signature Gating (Occlusion-Only)
    % Sphere beech mein aa jaye toh target hide ho jata hai — line-of-sight occlusion check
    local_meas     = cell(num_drones, 1);
    has_local_lock = false(num_drones, 1);

    for id = 1:num_drones
        pos_id = all_drone_pos(:, id);
        occ    = check_los_occlusion(pos_id, r_j_true, obstacle_spheres);
        is_drone_blind(id, k) = occ;

        det1.pos = r_j_true + sigma_target_meas * randn(3, 1);
        det1.rf  = sig_target.f_rf + 0.05 * randn;
        det1.ir  = sig_target.ir_temp + 15.0 * randn + (t_k >= target_p.t_burn) * 180.0;

        det2.pos = r_decoy1_true(:, k) + sigma_target_meas * randn(3, 1);
        det2.rf  = sig_decoy1.f_rf + 0.04 * randn;
        det2.ir  = sig_decoy1.ir_temp + 10.0 * randn;

        det3.pos = r_decoy2_true(:, k) + sigma_target_meas * randn(3, 1);
        det3.rf  = sig_decoy2.f_rf + 0.04 * randn;
        det3.ir  = sig_decoy2.ir_temp + 20.0 * randn;

        [z_meas, match_found] = match_target_signature( ...
            [det1, det2, det3], ...
            x_kf_swarm(1:3, id), ...
            P_est_swarm(1:3, 1:3, id), ...
            sig_target);

        if ~occ && match_found
            local_meas{id}     = z_meas;
            has_local_lock(id) = true;
        end
    end

    % 3. Decentralized Coordinated-Turn EKF (Joseph-Form Covariance Update)
    % Target ghoom raha hai isliye seedha CV filter kaam nahi karta — rotation matrix lagaya hai
    for id = 1:num_drones
        x_est_curr = x_kf_swarm(:, id);
        P_curr     = P_est_swarm(:, :, id);
        w_mem      = omega_turn_mem(id);

        if k == 1
            x_pred = x_est_curr;
            P_pred = P_curr;
        else
            d_th   = w_mem * dt;
            R_turn = [cos(d_th), -sin(d_th), 0; sin(d_th), cos(d_th), 0; 0, 0, 1];

            x_pred      = zeros(6, 1);
            x_pred(1:3) = x_est_curr(1:3) + x_est_curr(4:6) * dt;
            x_pred(4:6) = R_turn * x_est_curr(4:6);

            F_ct   = [eye(3), eye(3) * dt; zeros(3), R_turn];
            P_pred = F_ct * P_curr * F_ct' + Q_kf;
        end

        if has_local_lock(id)
            z      = local_meas{id};
            S_inn  = H_kf * P_pred * H_kf' + R_kf;
            K_gain = (P_pred * H_kf') / S_inn;
            IKH    = eye(6) - K_gain * H_kf;

            % Joseph form covariance update — numerical precision se symmetry bachi rehti hai
            x_upd = x_pred + K_gain * (z - H_kf * x_pred);
            P_upd = IKH * P_pred * IKH' + K_gain * R_kf * K_gain';
            P_upd = 0.5 * (P_upd + P_upd');

            x_kf_swarm(:, id)     = x_upd;
            P_est_swarm(:, :, id) = P_upd;

            % Estimate turn rate about world origin (assumes origin-centered orbit)
            % Velocity cross position se instant angular rate nikal ke low-pass smooth kiya hai
            r_xy_sq = x_upd(1)^2 + x_upd(2)^2;
            if r_xy_sq > 0.5
                omega_inst         = (x_upd(1)*x_upd(5) - x_upd(2)*x_upd(4)) / r_xy_sq;
                omega_turn_mem(id) = 0.85 * w_mem + 0.15 * omega_inst;
            end
        else
            x_kf_swarm(:, id)     = x_pred;
            P_est_swarm(:, :, id) = 0.5 * (P_pred + P_pred');
        end
    end

    % 4. Range-Checked Multi-Node Mesh Broadcast
    % Jo drone range mein hai aur sabse zyada confident (kam trace) hai, woh base ko report karega
    best_id = -1;
    min_tr  = inf;
    for id = 1:num_drones
        if norm(all_drone_pos(:, id) - base_station_pos) <= comm_range_max
            tr_id = trace(P_est_swarm(1:3, 1:3, id));
            if tr_id < min_tr
                min_tr  = tr_id;
                best_id = id;
            end
        end
    end

    if best_id > 0
        x_kf_base  = x_kf_swarm(:, best_id);
        P_est_base = P_est_swarm(:, :, best_id);
    elseif k > 1
        % No drone in base-station range: dead-reckon base track
        x_kf_base(1:3) = x_kf_base(1:3) + x_kf_base(4:6) * dt;
        F_cv           = [eye(3), eye(3) * dt; zeros(3), eye(3)];
        P_est_base     = F_cv * P_est_base * F_cv' + Q_kf;
    end
    r_target_est_bs(:, k) = x_kf_base(1:3);

    % Fuse only from peers with direct measurement lock (best trace in range)
    % Snapshot leke update karo, warna ek andha drone dusre andhe ka data copy maar lega!
    x_kf_snapshot = x_kf_swarm;
    P_snapshot    = P_est_swarm;
    w_snapshot    = omega_turn_mem;

    for id = 1:num_drones
        if ~has_local_lock(id)
            pos_self    = all_drone_pos(:, id);
            best_peer   = -1;
            min_peer_tr = inf;

            for peer = 1:num_drones
                if peer ~= id && has_local_lock(peer)
                    if norm(pos_self - all_drone_pos(:, peer)) <= comm_range_max
                        tr_p = trace(P_snapshot(1:3, 1:3, peer));
                        if tr_p < min_peer_tr
                            min_peer_tr = tr_p;
                            best_peer   = peer;
                        end
                    end
                end
            end

            if best_peer > 0
                x_kf_swarm(:, id)     = x_kf_snapshot(:, best_peer);
                P_est_swarm(:, :, id) = P_snapshot(:, :, best_peer) + eye(6) * 0.01;
                omega_turn_mem(id)    = w_snapshot(best_peer);
            elseif best_id > 0 && norm(pos_self - base_station_pos) <= comm_range_max
                x_kf_swarm(:, id)     = x_kf_base;
                P_est_swarm(:, :, id) = P_est_base + eye(6) * 0.02;
            end
        end
        r_target_est_sw(:, k, id) = x_kf_swarm(1:3, id);
    end

    % 5. Collaborative Online 3D LiDAR Mapping (Full Attitude Rotation)
    % Pehle sirf yaw rotate ho raha tha aur rays hawa mein seedhi nikal rahi thi, ab poora R matrix hai
    step_pts   = zeros(3, 0);
    step_v_new = zeros(3, 0);
    for id = 1:num_drones
        pts = simulate_lidar_scan(all_drone_pos(:, id), x_drones(10:12, k, id), ...
                                  obstacle_spheres, sensor, lidar_rng);
        if ~isempty(pts)
            step_pts = [step_pts, pts]; 
            for p_idx = 1:size(pts, 2)
                pt = pts(:, p_idx);
                % Integer voxel hashing avoids '-0.00' vs '0.00' duplicate keys
                % "+ 0" karna pada kyunki sprintf '-0.00' aur '0.00' ko alag voxel maan leta tha!
                ix    = round(pt(1) / voxel_res) + 0;
                iy    = round(pt(2) / voxel_res) + 0;
                iz    = round(pt(3) / voxel_res) + 0;
                v_key = sprintf('%d_%d_%d', ix, iy, iz);
                if ~isKey(discovered_map, v_key)
                    vox_center            = [ix; iy; iz] * voxel_res;
                    discovered_map(v_key) = vox_center;
                    step_v_new            = [step_v_new, vox_center]; %#ok<AGROW>
                end
            end
        end
    end
    scanned_pts_hist{k} = step_pts;
    new_voxels_hist{k}  = step_v_new;

    % 6. Integrate 19D Dynamics to k + 1 with Deflected Standoff Waypoints
    % Har drone ko target ke peeche arc mein rakho, par sphere ke andar mat bhejo
    if k < N
        for id = 1:num_drones
            state_19      = x_drones(:, k, id);
            x_target_self = x_kf_swarm(:, id);
            w_turn_self   = omega_turn_mem(id);

            % Nominal circular standoff waypoint around origin-centered track
            R_tgt         = max(norm(x_target_self(1:2)), 1.5);
            th_tgt        = atan2(x_target_self(2), x_target_self(1));
            d_th_standoff = 2 * asin(min(d_safe / (2 * R_tgt), 0.95)) - drone_spread_angles(id);
            th_des        = th_tgt - d_th_standoff;

            r_des = [R_tgt * cos(th_des); ...
                     R_tgt * sin(th_des); ...
                     x_target_self(3) + drone_z_offsets(id)];

            % Deflect reference waypoint outside the ECBF obstacle margin
            % (radius + body + clearance_floor + 0.30 m -> 0.70 m physical clearance)
            % Waypoint hi andar hoga toh controller pagal hoke sphere se ladega
            for s_idx = 1:size(obstacle_spheres, 1)
                c_s = obstacle_spheres(s_idx, 1:3)';
                r_s = obstacle_spheres(s_idx, 4) + r_drone_body + clearance_floor_m + 0.30;
                vec = r_des - c_s;
                if norm(vec) < r_s
                    n_def = safe_unit_vec(vec, [1; 0; 0]);
                    r_des = c_s + r_s * n_def;
                end
            end

            dr_des  = [-R_tgt * w_turn_self * sin(th_des); ...
                        R_tgt * w_turn_self * cos(th_des); ...
                        x_target_self(6)];
            ddr_des = [-R_tgt * (w_turn_self^2) * cos(th_des); ...
                       -R_tgt * (w_turn_self^2) * sin(th_des); ...
                        0];

            % ode45 chala ke dil dhadakta rehta tha ki kahin tolerance fail na ho jaye
            [~, seg] = ode45(@(t, x) quad_19d_ode(t, x, t_k, r_des, dr_des, ddr_des, x_target_self(1:3), ...
                                    m, g, I, invI, Ax, Ay, Az, M_alloc, kt, kd, arm_d, tau_m, tau_a, ...
                                    omega_min, omega_max, Kp_pos, Kd_pos, K_phi, K_theta, K_psi, ...
                                    obstacle_spheres, all_drone_pos, all_drone_vel, id, ...
                                    clearance_floor_m, r_drone_body), [t_k, t_k + dt], state_19, ode_opts);

            x_drones(:, k+1, id) = seg(end, :)';
        end
    end
end

% Dynamic pass/fail reporting for both obstacles and inter-drone separation
% Apni hi code ki izzat bachane ke liye honest PASS/WARNING/FAIL print karo
min_obs_clr = min(min_clr_drones(:));
if min_obs_clr >= clearance_floor_m
    clr_status = sprintf('PASS (>= %.2f m)', clearance_floor_m);
elseif min_obs_clr > 0
    clr_status = sprintf('WARNING (< %.2f m, collision-free)', clearance_floor_m);
else
    clr_status = 'FAIL (collision detected)';
end

min_inter_clr = min(min_inter_drone);
if min_inter_clr >= clearance_floor_m
    inter_status = sprintf('PASS (>= %.2f m)', clearance_floor_m);
elseif min_inter_clr > 0
    inter_status = sprintf('WARNING (< %.2f m, collision-free)', clearance_floor_m);
else
    inter_status = 'FAIL (collision detected)';
end

% Bhai jab dono pe PASS aaya tha na, us din asli sukoon mila tha
fprintf('Simulation complete.\n');
fprintf('  - Target Separation Bounds: [%.2f m, %.2f m]\n', min(sep_drones(:)), max(sep_drones(:)));
fprintf('  - Minimum Obstacle Clearance: %.2f m [%s]\n', min_obs_clr, clr_status);
fprintf('  - Minimum Inter-Drone Separation: %.2f m [%s]\n', min_inter_clr, inter_status);
fprintf('  - Unique Voxels Mapped (%.2f m res): %d\n', voxel_res, discovered_map.Count);

%% 8. Diagnostic Telemetry Plots
% Graphs sahi dikhein iske liye legend placement tak pe alag se jung ladi hai
figure('Name', '19-State UAV Telemetry & Safety Margins', 'Color', 'w', 'Position', [50 40 1350 750]);

subplot(2, 2, 1);
h_t  = plot3(r_target_true(1,:), r_target_true(2,:), r_target_true(3,:), 'r--', 'LineWidth', 1.8); hold on;
h_o1 = plot3(r_decoy1_true(1,:), r_decoy1_true(2,:), r_decoy1_true(3,:), 'Color', [0.4 0.4 0.4], 'LineStyle', ':', 'LineWidth', 1.1);
h_o2 = plot3(r_decoy2_true(1,:), r_decoy2_true(2,:), r_decoy2_true(3,:), 'Color', [0.6 0.3 0.1], 'LineStyle', '-.', 'LineWidth', 1.1);
h_p1 = plot3(x_drones(1,:,1), x_drones(2,:,1), x_drones(3,:,1), 'b-', 'LineWidth', 1.5);
h_p2 = plot3(x_drones(1,:,2), x_drones(2,:,2), x_drones(3,:,2), 'm-', 'LineWidth', 1.3);
h_p3 = plot3(x_drones(1,:,3), x_drones(2,:,3), x_drones(3,:,3), 'c-', 'LineWidth', 1.3);

if discovered_map.Count > 0
    all_voxels = cell2mat(values(discovered_map));
    h_vox = scatter3(all_voxels(1,:), all_voxels(2,:), all_voxels(3,:), 15, all_voxels(3,:), 'filled');
    colormap(gca, 'parula');
    legend([h_t, h_o1, h_o2, h_p1, h_p2, h_p3, h_vox], ...
           {'Target', 'Decoy 1', 'Decoy 2', 'Drone 1', 'Drone 2', 'Drone 3', 'Mapped Voxels'}, ...
           'Location', 'northeast');
else
    legend([h_t, h_o1, h_o2, h_p1, h_p2, h_p3], ...
           {'Target', 'Decoy 1', 'Decoy 2', 'Drone 1', 'Drone 2', 'Drone 3'}, ...
           'Location', 'northeast');
end
grid on; axis equal; xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title('3D Pursuit: 19-State UAV Tracks & Online Voxel Map');
view(45, 25);

subplot(2, 2, 2);
plot(t_eval, sep_drones(1,:), 'b-', 'LineWidth', 1.6); hold on;
plot(t_eval, sep_drones(2,:), 'm-', 'LineWidth', 1.4);
plot(t_eval, sep_drones(3,:), 'c-', 'LineWidth', 1.4);
yline(d_safe, 'r--', sprintf('%.1f m Standoff', d_safe), ...
      'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left', 'LabelVerticalAlignment', 'bottom');
grid on; xlabel('Time (s)'); ylabel('Distance (m)');
title('Individual Standoff Separation to Target');
legend('Drone 1', 'Drone 2', 'Drone 3', 'Location', 'best');
ylim([min(2.5, min(sep_drones(:)) - 0.3), max(7.5, max(sep_drones(:)) + 0.3)]);

subplot(2, 2, 3);
plot(t_eval, squeeze(x_drones(7, :, 1)), 'r-', 'LineWidth', 1.2); hold on;
plot(t_eval, squeeze(x_drones(8, :, 1)), 'g-', 'LineWidth', 1.2);
plot(t_eval, squeeze(x_drones(9, :, 1)), 'b-', 'LineWidth', 1.2);
grid on; xlabel('Time (s)'); ylabel('Acceleration (m/s^2)');
title('Drone 1 Filtered Linear Acceleration States [a_x, a_y, a_z]');
legend('a_x', 'a_y', 'a_z', 'Location', 'best');
y_a = max(15, max(max(abs(x_drones(7:9, :, 1)))) + 1.5);
ylim([-y_a, y_a]);

subplot(2, 2, 4);
h_id  = plot(t_eval, min_inter_drone, 'Color', [0.1 0.6 0.1], 'LineWidth', 1.6); hold on;
h_obs = plot(t_eval, min(min_clr_drones, [], 1), 'k-', 'LineWidth', 1.6);
h_flr = yline(clearance_floor_m, 'r--', 'LineWidth', 1.4);
h_col = yline(0.0, 'r-', 'LineWidth', 1.2);
grid on; xlabel('Time (s)'); ylabel('Distance (m)');
title('Safety Margins: Obstacle & Inter-Drone Clearance');
legend([h_id, h_obs, h_flr, h_col], ...
       {'Inter-Drone Clearance', 'Obstacle Clearance Floor', ...
        sprintf('Safety Floor (%.2f m)', clearance_floor_m), 'Collision Boundary'}, ...
       'Location', 'northwest');
y_lo = min(-0.2, min([min_obs_clr, min_inter_clr]) - 0.2);
y_hi = max(4.2, max(min_inter_drone) + 0.5);
ylim([y_lo, y_hi]);

%% 9. Real-Time Dual-Viewport Visualizer
% Left side 3D chase view, right side top-down tactical map — dono ek sath live chalte hain
fig_anim = figure('Name', 'Real-Time Pursuit & Online Voxel Map Visualizer', ...
                  'Color', 'w', 'Position', [60 30 1320 720]);

ax_chase = subplot(1, 2, 1, 'Parent', fig_anim);
grid(ax_chase, 'on'); hold(ax_chase, 'on'); axis(ax_chase, 'equal'); box(ax_chase, 'on');
view(ax_chase, 45, 25);
xlabel(ax_chase, 'X (m)'); ylabel(ax_chase, 'Y (m)'); zlabel(ax_chase, 'Z (m)');
title(ax_chase, '3D View: 19-State Flight, Mesh Links & LiDAR Hits', 'FontSize', 10);
xlim(ax_chase, [-9.5, 9.5]); ylim(ax_chase, [-9.5, 9.5]); zlim(ax_chase, [0, 10.5]);

[sx, sy, sz] = sphere(20);
for s_idx = 1:size(obstacle_spheres, 1)
    surf(ax_chase, obstacle_spheres(s_idx, 1) + obstacle_spheres(s_idx, 4)*sx, ...
                   obstacle_spheres(s_idx, 2) + obstacle_spheres(s_idx, 4)*sy, ...
                   obstacle_spheres(s_idx, 3) + obstacle_spheres(s_idx, 4)*sz, ...
         'FaceColor', [0.35 0.35 0.35], 'FaceAlpha', 0.40, 'EdgeColor', 'none');
end

h_tgt_cam  = scatter3(ax_chase, r_target_true(1,1), r_target_true(2,1), r_target_true(3,1), 140, 'r', 'filled');
h_dec1_cam = scatter3(ax_chase, r_decoy1_true(1,1), r_decoy1_true(2,1), r_decoy1_true(3,1), 60, [0.4 0.4 0.4], 'd', 'filled');
h_dec2_cam = scatter3(ax_chase, r_decoy2_true(1,1), r_decoy2_true(2,1), r_decoy2_true(3,1), 60, [0.6 0.3 0.1], '^', 'filled');

h_d1 = scatter3(ax_chase, 0, 0, 0, 90, 'b', 'filled');
h_d2 = scatter3(ax_chase, 0, 0, 0, 70, 'm', 'filled');
h_d3 = scatter3(ax_chase, 0, 0, 0, 70, 'c', 'filled');

h_lidar_hits = plot3(ax_chase, nan, nan, nan, 'g.', 'MarkerSize', 10);

h_mesh_12 = plot3(ax_chase, [0 0], [0 0], [0 0], 'Color', [0 0.8 1], 'LineWidth', 1.2, 'LineStyle', '--');
h_mesh_13 = plot3(ax_chase, [0 0], [0 0], [0 0], 'Color', [0 0.8 1], 'LineWidth', 1.2, 'LineStyle', '--');
h_mesh_23 = plot3(ax_chase, [0 0], [0 0], [0 0], 'Color', [0 0.8 1], 'LineWidth', 1.2, 'LineStyle', '--');

ax_base = subplot(1, 2, 2, 'Parent', fig_anim);
grid(ax_base, 'on'); hold(ax_base, 'on'); axis(ax_base, 'equal'); box(ax_base, 'on');
view(ax_base, 0, 90);
xlabel(ax_base, 'X (m)'); ylabel(ax_base, 'Y (m)');
title(ax_base, 'Top-Down Tactical View (Persistent Online Voxels)', 'FontSize', 10);
xlim(ax_base, [-9.5, 9.5]); ylim(ax_base, [-9.5, 9.5]);

scatter(ax_base, base_station_pos(1), base_station_pos(2), 70, 'k', 's', 'filled');
h_map_voxels = scatter(ax_base, [], [], 18, [0 0.4 0.9], 'filled');
h_tgt_base   = scatter(ax_base, r_target_true(1,1), r_target_true(2,1), 120, 'r', 'filled');
h_dec1_base  = scatter(ax_base, r_decoy1_true(1,1), r_decoy1_true(2,1), 40, [0.4 0.4 0.4], 'd', 'filled');
h_dec2_base  = scatter(ax_base, r_decoy2_true(1,1), r_decoy2_true(2,1), 40, [0.6 0.3 0.1], '^', 'filled');

h_d1_base = scatter(ax_base, 0, 0, 70, 'b', 'filled', 'MarkerEdgeColor', 'k');
h_d2_base = scatter(ax_base, 0, 0, 50, 'm', 'filled', 'MarkerEdgeColor', 'k');
h_d3_base = scatter(ax_base, 0, 0, 50, 'c', 'filled', 'MarkerEdgeColor', 'k');

target_fps = 30;
frame_dt   = 1 / target_fps;
t_playback = 0:frame_dt:sim_time;

% 50 Hz sim data ko 30 fps playback pe interpolate kar rahe hain taaki animation smooth chale
d1_interp     = interp1(t_eval, squeeze(x_drones(1:3, :, 1))', t_playback);
d2_interp     = interp1(t_eval, squeeze(x_drones(1:3, :, 2))', t_playback);
d3_interp     = interp1(t_eval, squeeze(x_drones(1:3, :, 3))', t_playback);
r_t_interp    = interp1(t_eval, r_target_true', t_playback);
r_dec1_interp = interp1(t_eval, r_decoy1_true', t_playback);
r_dec2_interp = interp1(t_eval, r_decoy2_true', t_playback);

tic;
last_eval_idx = 0;
accum_vox_xy  = zeros(2, 0);

for k = 1:length(t_playback)
    t_curr   = t_playback(k);
    idx_eval = min(floor(t_curr / dt) + 1, N);

    p_t  = r_t_interp(k, :)';
    p_d1 = d1_interp(k, :)';
    p_d2 = d2_interp(k, :)';
    p_d3 = d3_interp(k, :)';

    set(h_tgt_cam,  'XData', p_t(1), 'YData', p_t(2), 'ZData', p_t(3));
    set(h_dec1_cam, 'XData', r_dec1_interp(k,1), 'YData', r_dec1_interp(k,2), 'ZData', r_dec1_interp(k,3));
    set(h_dec2_cam, 'XData', r_dec2_interp(k,1), 'YData', r_dec2_interp(k,2), 'ZData', r_dec2_interp(k,3));

    set(h_d1, 'XData', p_d1(1), 'YData', p_d1(2), 'ZData', p_d1(3));
    set(h_d2, 'XData', p_d2(1), 'YData', p_d2(2), 'ZData', p_d2(3));
    set(h_d3, 'XData', p_d3(1), 'YData', p_d3(2), 'ZData', p_d3(3));

    pts_step = scanned_pts_hist{idx_eval};
    if ~isempty(pts_step)
        set(h_lidar_hits, 'XData', pts_step(1,:), 'YData', pts_step(2,:), 'ZData', pts_step(3,:));
    else
        set(h_lidar_hits, 'XData', [], 'YData', [], 'ZData', []);
    end

    % Accumulate newly discovered unique voxels without flickering
    % Pehle points halve karne pe map blink hota tha — ab sirf naye voxels jodte jao
    if idx_eval > last_eval_idx
        for j = (last_eval_idx + 1):idx_eval
            nv = new_voxels_hist{j};
            if ~isempty(nv)
                accum_vox_xy = [accum_vox_xy, nv(1:2, :)]; %#ok<AGROW>
            end
        end
        last_eval_idx = idx_eval;
    end

    if ~isempty(accum_vox_xy)
        set(h_map_voxels, 'XData', accum_vox_xy(1,:), 'YData', accum_vox_xy(2,:));
    end

    update_mesh_link(h_mesh_12, p_d1, p_d2, comm_range_max);
    update_mesh_link(h_mesh_13, p_d1, p_d3, comm_range_max);
    update_mesh_link(h_mesh_23, p_d2, p_d3, comm_range_max);

    set(h_tgt_base,  'XData', p_t(1), 'YData', p_t(2));
    set(h_dec1_base, 'XData', r_dec1_interp(k,1), 'YData', r_dec1_interp(k,2));
    set(h_dec2_base, 'XData', r_dec2_interp(k,1), 'YData', r_dec2_interp(k,2));

    set(h_d1_base, 'XData', p_d1(1), 'YData', p_d1(2));
    set(h_d2_base, 'XData', p_d2(1), 'YData', p_d2(2));
    set(h_d3_base, 'XData', p_d3(1), 'YData', p_d3(2));

    drawnow limitrate;
    elapsed    = toc;
    pause_time = frame_dt - (elapsed - (k - 1) * frame_dt);
    if pause_time > 0, pause(pause_time); end
end

%% =========================================================================
%  LOCAL HELPER FUNCTIONS
%  =========================================================================

% Guarded Unit-Vector Normalization
% Zero se divide hoke NaN aaya toh poora trajectory uad jata hai — isliye ye guard
function u = safe_unit_vec(v, fallback)
    nrm = norm(v);
    if nrm > 1e-6
        u = v / nrm;
    else
        u = fallback;
    end
end

% ZYX Body-to-Inertial Rotation Matrix
% Euler angles (roll, pitch, yaw) se body frame ke vector ko world frame mein badalta hai
function R = euler_to_rotm(euler)
    phi   = euler(1);
    theta = euler(2);
    psi   = euler(3);
    R = [cos(theta)*cos(psi), sin(phi)*sin(theta)*cos(psi) - cos(phi)*sin(psi), cos(phi)*sin(theta)*cos(psi) + sin(phi)*sin(psi);
         cos(theta)*sin(psi), sin(phi)*sin(theta)*sin(psi) + cos(phi)*cos(psi), cos(phi)*sin(theta)*sin(psi) - sin(phi)*cos(psi);
        -sin(theta),          sin(phi)*cos(theta),                              cos(phi)*cos(theta)];
end

% Range-Gated Mesh Link Plot Helper
function update_mesh_link(h_line, p_a, p_b, range_max)
    if norm(p_a - p_b) <= range_max
        set(h_line, 'XData', [p_a(1), p_b(1)], 'YData', [p_a(2), p_b(2)], 'ZData', [p_a(3), p_b(3)]);
    else
        set(h_line, 'XData', [], 'YData', [], 'ZData', []);
    end
end

% 19-State Quadcopter ODE with Multi-Agent & Obstacle 2nd-Order ECBF Projection
% Yeh poore code ka dil hai — isi function ko sabse zyada baar tod-marod ke sahi kiya hai
function dxdt = quad_19d_ode(t, x, t_k, r_des, dr_des, ddr_des, r_target_est, ...
                             m, g, I, invI, Ax, Ay, Az, M_alloc, kt, kd, arm_d, tau_m, tau_a, ...
                             omega_min, omega_max, Kp, Kd, K_phi, K_theta, K_psi, ...
                             spheres, all_drone_pos, all_drone_vel, self_id, ...
                             clearance_floor_m, r_drone_body)
    pos        = x(1:3);
    vel        = x(4:6);
    accel_stat = x(7:9);
    euler      = x(10:12);
    rates      = x(13:15);
    w_rot      = x(16:19);

    phi   = euler(1); theta = euler(2); psi = euler(3);
    p     = rates(1); q     = rates(2); r   = rates(3);

    dt_sub  = max(0, t - t_k);
    los     = r_target_est - pos;
    psi_cmd = atan2(los(2), los(1));

    % 1. Soft Repulsive & Tangential Steering Field (Oracle Obstacles)
    % Smooth quintic curve se repulsion shuru hota hai taaki jhatka na lage
    F_avoid       = [0; 0; 0];
    d_inf         = 2.4;
    r_margin_soft = r_drone_body + clearance_floor_m + 0.15; % 0.80 m -> 0.55 m surface clearance
    min_dist_surf = inf;

    for s_idx = 1:size(spheres, 1)
        sph_c = spheres(s_idx, 1:3)';
        sph_r = spheres(s_idx, 4) + r_margin_soft;

        vec = pos - sph_c;
        d_s = norm(vec) - sph_r;
        n   = safe_unit_vec(vec, [0; 0; 1]);

        min_dist_surf = min(min_dist_surf, d_s);

        if d_s < d_inf
            u_bar     = max(0, min(1, 1 - d_s / d_inf));
            s_quintic = 10*(u_bar^3) - 15*(u_bar^4) + 6*(u_bar^5);
            a_pos_rep = (12.0 * s_quintic + 1.50 / max(d_s, 0.08)) * n;

            v_inward = max(0, -dot(vel, n));
            a_brake  = (v_inward * (6.0 + 2.5 / max(d_s, 0.08))) * n;

            % Tangential push taaki drone sphere ke saamne atak ke dead-lock na bana le
            v_tangent = vel - dot(vel, n) * n;
            a_tangent = [0; 0; 0];
            if norm(v_tangent) > 0.1
                u_track_dir = dr_des / max(norm(dr_des), 0.1);
                t_dir       = v_tangent / norm(v_tangent);
                if dot(t_dir, u_track_dir) < 0
                    t_dir = -t_dir;
                end
                a_tangent = (4.5 * s_quintic) * t_dir;
            end

            F_avoid = F_avoid + m * (a_pos_rep + a_brake + a_tangent);
        end
    end

    % 2. Soft Inter-Drone Repulsion (Propagated Peer State)
    % Dusre drones ko step ke andar bhi aage propagate kar rahe hain — frozen position pe bhid jaate the
    r_swarm_soft = 2.2;
    num_peers    = size(all_drone_pos, 2);
    for other_id = 1:num_peers
        if other_id ~= self_id
            v_other    = all_drone_vel(:, other_id);
            p_other    = all_drone_pos(:, other_id) + v_other * dt_sub;
            vec_drone  = pos - p_other;
            dist_drone = norm(vec_drone);

            if dist_drone < r_swarm_soft
                n_drone      = safe_unit_vec(vec_drone, [0; 0; 1]);
                delta_d      = r_swarm_soft - dist_drone;
                surf_gap     = max(dist_drone - 2 * r_drone_body, 0.10);
                a_drone_pos  = (10.0 * (delta_d / r_swarm_soft)^2 + 1.5 / surf_gap) * n_drone;

                v_approach   = max(0, -dot(vel - v_other, n_drone));
                a_drone_damp = (v_approach * (5.0 + 2.0 / surf_gap)) * n_drone;
                F_avoid      = F_avoid + m * (a_drone_pos + a_drone_damp);
            end
        end
    end

    max_a_avoid = 18.0;
    if norm(F_avoid) > m * max_a_avoid
        F_avoid = (m * max_a_avoid) * (F_avoid / norm(F_avoid));
    end

    % 3. Strip Inward Position, Velocity (dr_des), and Accel Feedforward
    % Ye wali galti pakadne mein ghanton lage: tracking ka dr_des hi sphere ke andar kheench raha tha!
    dr_safe      = dr_des;
    ddr_safe     = ddr_des;
    pos_err      = r_des - pos;
    pos_err(1:2) = max(-2.0, min(2.0, pos_err(1:2)));
    pos_err(3)   = max(-1.0, min(1.0, pos_err(3)));

    tracking_scale = 1.0;
    if min_dist_surf < d_inf
        u_track        = max(0, min(1, min_dist_surf / d_inf));
        tracking_scale = max(0.10, 3*(u_track^2) - 2*(u_track^3));
    end

    for s_idx = 1:size(spheres, 1)
        sph_c = spheres(s_idx, 1:3)';
        sph_r = spheres(s_idx, 4) + r_margin_soft;
        vec   = pos - sph_c;
        if norm(vec) - sph_r < d_inf
            n_s = safe_unit_vec(vec, [0; 0; 1]);
            if dot(ddr_safe, n_s) < 0, ddr_safe = ddr_safe - dot(ddr_safe, n_s) * n_s; end
            if dot(dr_safe,  n_s) < 0, dr_safe  = dr_safe  - dot(dr_safe,  n_s) * n_s; end
            if dot(pos_err,  n_s) < 0, pos_err  = pos_err  - dot(pos_err,  n_s) * n_s; end
        end
    end

    for other_id = 1:num_peers
        if other_id ~= self_id
            v_other   = all_drone_vel(:, other_id);
            p_other   = all_drone_pos(:, other_id) + v_other * dt_sub;
            vec_drone = pos - p_other;
            if norm(vec_drone) < r_swarm_soft
                n_d       = safe_unit_vec(vec_drone, [0; 0; 1]);
                v_rel_des = dr_safe - v_other;
                if dot(v_rel_des, n_d) < 0, dr_safe = dr_safe - dot(v_rel_des, n_d) * n_d; end
                if dot(pos_err,   n_d) < 0, pos_err = pos_err - dot(pos_err,   n_d) * n_d; end
            end
        end
    end

    accel_cmd      = zeros(3, 1);
    accel_cmd(1:2) = ddr_safe(1:2) + Kd(1:2) .* (dr_safe(1:2) - vel(1:2)) + ...
                     (tracking_scale * Kp(1:2)) .* pos_err(1:2) + (F_avoid(1:2) / m);
    accel_cmd(3)   = ddr_safe(3) + Kd(3) * (dr_safe(3) - vel(3)) + ...
                     Kp(3) * pos_err(3) + (F_avoid(3) / m);

    accel_cmd(1:2) = max(-16.0, min(16.0, accel_cmd(1:2)));
    accel_cmd(3)   = max(-6.0,  min(6.0,  accel_cmd(3)));

    % 4. Iterative 2nd-Order Exponential CBF Half-Space Projection (POCS)
    %    Enforces n' * a >= b across ALL active obstacles and peer pairs
    % Bina QP toolbox ke poora safety projection — 8 iteration POCS lagaya tab jaake chain aaya!
    C_n = zeros(3, 0);
    C_b = zeros(0, 1);
    C_h = zeros(0, 1);

    % Obstacle ECBFs: h = 0 sits at 0.60 m physical clearance (0.20 m lag buffer above 0.40 m floor)
    % Condition: h_ddot + 2*lam*h_dot + lam^2*h >= 0 matlab drone boundary nahi todega
    r_margin_cbf = r_drone_body + clearance_floor_m + 0.20;
    lam_obs      = 2.0;
    for s_idx = 1:size(spheres, 1)
        sph_c = spheres(s_idx, 1:3)';
        sph_r = spheres(s_idx, 4) + r_margin_cbf;
        vec   = pos - sph_c;
        h_s   = norm(vec) - sph_r;
        if h_s < 2.2
            n_s   = safe_unit_vec(vec, [0; 0; 1]);
            h_dot = dot(n_s, vel);
            b_s   = -2 * lam_obs * h_dot - (lam_obs^2) * h_s;
            C_n   = [C_n, n_s]; 
            C_b   = [C_b; b_s]; 
            C_h   = [C_h; h_s]; 
        end
    end

    % Inter-drone ECBFs: h = 0 sits at 1.00 m physical gap (R_pair = 1.50 m)
    % 0.90 cooperative factor shares responsibility with earlier braking onset
    % Pehle lam=3.0 tha toh last moment pe zor se brake marta tha aur overshoot kar jata tha
    R_pair_cbf = 2 * r_drone_body + 1.00;
    lam_drone  = 2.2;
    for other_id = 1:num_peers
        if other_id ~= self_id
            v_other = all_drone_vel(:, other_id);
            p_other = all_drone_pos(:, other_id) + v_other * dt_sub;
            vec_d   = pos - p_other;
            dist_d  = norm(vec_d);
            if dist_d < 3.2
                n_ij   = safe_unit_vec(vec_d, [0; 0; 1]);
                h_ij   = dist_d - R_pair_cbf;
                h_dot  = dot(n_ij, vel - v_other);
                b_ij   = 0.90 * (-2 * lam_drone * h_dot - (lam_drone^2) * h_ij);
                C_n    = [C_n, n_ij];
                C_b    = [C_b; b_ij]; 
                C_h    = [C_h; h_ij]; 
            end
        end
    end

    if ~isempty(C_b)
        % Order constraints farthest -> closest so the tightest hazard wins last
        % Sabse kareeb wala khatra aakhri mein project hoga taaki usi ki baat maani jaye
        [~, order] = sort(C_h, 'descend');
        C_n = C_n(:, order);
        C_b = C_b(order);

        for iter = 1:8
            for c_idx = 1:length(C_b)
                n_c    = C_n(:, c_idx);
                a_proj = dot(accel_cmd, n_c);
                if a_proj < C_b(c_idx)
                    accel_cmd = accel_cmd + (C_b(c_idx) - a_proj) * n_c;
                end
            end
        end
        accel_cmd(1:2) = max(-18.0, min(18.0, accel_cmd(1:2)));
        accel_cmd(3)   = max(-8.0,  min(12.0, accel_cmd(3)));
    end

    % 5. Exact Thrust-Vector Attitude Mapping (48 deg tilt, 30 N cap)
    % Small-angle (1/g) approximation high-G turn mein fail ho raha tha, ab exact atan2/asin hai
    a_tot   = [accel_cmd(1); accel_cmd(2); accel_cmd(3) + g];
    a_norm  = max(norm(a_tot), 1.0);
    a_x_yaw =  a_tot(1)*cos(psi) + a_tot(2)*sin(psi);
    a_y_yaw = -a_tot(1)*sin(psi) + a_tot(2)*cos(psi);
    a_z_yaw =  max(a_tot(3), 0.5);

    tilt_limit = deg2rad(48);
    phi_cmd    = asin(max(-sin(tilt_limit), min(sin(tilt_limit), -a_y_yaw / a_norm)));
    theta_cmd  = max(-tilt_limit, min(tilt_limit, atan2(a_x_yaw, a_z_yaw)));

    cos_tilt = max(cos(phi)*cos(theta), 0.5);
    U1_des   = max(0.5, min(30.0, m * a_tot(3) / cos_tilt));

    psi_err   = atan2(sin(psi - psi_cmd), cos(psi - psi_cmd));
    tau_phi   = max(-1.20, min(1.20, -K_phi   * [phi - phi_cmd;     p]));
    tau_theta = max(-1.20, min(1.20, -K_theta * [theta - theta_cmd; q]));
    tau_psi   = max(-0.35, min(0.35, -K_psi   * [psi_err;           r]));

    % Motor speed mixer with rotor speed saturation
    w_base_sq = U1_des / (4 * kt);
    dw_phi    = tau_phi   / (4 * arm_d * kt);
    dw_theta  = tau_theta / (4 * arm_d * kt);
    dw_psi    = tau_psi   / (4 * kd);

    w_cmd_sq = [ ...
        w_base_sq - dw_phi + dw_theta - dw_psi;
        w_base_sq + dw_phi - dw_theta - dw_psi;
        w_base_sq + dw_phi + dw_theta + dw_psi;
        w_base_sq - dw_phi - dw_theta + dw_psi
    ];
    w_cmd_sq  = min(max(w_cmd_sq, omega_min^2), omega_max^2);
    omega_cmd = sqrt(w_cmd_sq);

    % First-order motor lag: rotor ekdum jump nahi kar sakta, tau_m time leta hai
    w_rot_dot = (omega_cmd - w_rot) / tau_m;

    u_achieved     = M_alloc * (w_rot.^2);
    U1_actual      = u_achieved(1);
    torques_actual = u_achieved(2:4);

    R               = euler_to_rotm(euler);
    drag            = [Ax*vel(1); Ay*vel(2); Az*vel(3)];
    thrust_inertial = R * [0; 0; U1_actual];
    a_instantaneous = [0; 0; -g] + (thrust_inertial - drag) / m;

    % Filtered acceleration plant lag (isi ki wajah se 16 ke badle 19 states hain)
    accel_dot = (a_instantaneous - accel_stat) / tau_a;

    W = [1, sin(phi)*tan(theta),  cos(phi)*tan(theta);
         0, cos(phi),            -sin(phi);
         0, sin(phi)/cos(theta),  cos(phi)/cos(theta)];
    euler_dot = W * rates;
    % Euler rigid-body equation: I*omega_dot = tau - omega x (I*omega)
    rates_dot = invI * (torques_actual - cross(rates, I * rates));

    dxdt = [vel; accel_stat; accel_dot; euler_dot; rates_dot; w_rot_dot];
end

% Multimodal RF/IR Signature Discrimination & Mahalanobis Gating
% Sirf position gate nahi, RF + IR score mila ke decoy ko laat maarta hai
function [best_meas, match_found] = match_target_signature(detections, pred_pos, P_pos, sig_profile)
    best_meas   = [0; 0; 0];
    best_score  = inf;
    match_found = false;

    P_reg = P_pos + eye(3) * 0.05;

    for i = 1:length(detections)
        det = detections(i);

        res_pos       = det.pos - pred_pos;
        d_mahalanobis = res_pos' * (P_reg \ res_pos);

        d_rf = abs(det.rf - sig_profile.f_rf) / sig_profile.sigma_rf;
        d_ir = abs(det.ir - sig_profile.ir_temp) / sig_profile.sigma_ir;

        if d_rf < 3.0 && d_ir < 3.5 && d_mahalanobis < 25.0
            cost = d_mahalanobis + 4.0 * (d_rf^2) + 3.0 * (d_ir^2);
            if cost < best_score
                best_score  = cost;
                best_meas   = det.pos;
                match_found = true;
            end
        end
    end
end

% Raycast Line-of-Sight Occlusion Check
% Drone aur target ke beech ke segment par kisi sphere ki doori radius se kam hui toh blind!
function occluded = check_los_occlusion(p_drone, p_target, spheres)
    occluded = false;
    los_vec  = p_target - p_drone;
    los_dist = norm(los_vec);
    if los_dist < 1e-3, return; end
    u_los = los_vec / los_dist;

    for s = 1:size(spheres, 1)
        sph_c = spheres(s, 1:3)';
        sph_r = spheres(s, 4);

        v_co   = sph_c - p_drone;
        t_proj = dot(v_co, u_los);

        if t_proj > 0 && t_proj < los_dist
            closest_pt   = p_drone + t_proj * u_los;
            dist_to_line = norm(closest_pt - sph_c);
            if dist_to_line < sph_r
                occluded = true;
                return;
            end
        end
    end
end

% Ray-Casting 3D LiDAR Sensor Simulation (Body-Frame Rotated by Full Attitude)
% Ray-sphere quadratic solve karke sabse kareeb wala hit point nikalta hai (with noise)
function scan_points = simulate_lidar_scan(drone_pos, drone_euler, spheres, sensor, lidar_rng)
    scan_points = zeros(3, 0);
    R_bw        = euler_to_rotm(drone_euler);

    azimuths   = linspace(-sensor.fov_az/2, sensor.fov_az/2, 10);
    elevations = linspace(-sensor.fov_el/2, sensor.fov_el/2, 6);

    for az_rel = azimuths
        for el = elevations
            ray_body    = [cos(el)*cos(az_rel); cos(el)*sin(az_rel); sin(el)];
            ray_dir     = R_bw * ray_body;
            closest_hit = inf;
            hit_pt      = [];

            for s = 1:size(spheres, 1)
                sph_c = spheres(s, 1:3)';
                sph_r = spheres(s, 4);

                oc   = drone_pos - sph_c;
                b    = dot(ray_dir, oc);
                c    = dot(oc, oc) - sph_r^2;
                disc = b^2 - c;

                if disc > 0
                    t_hit = -b - sqrt(disc);
                    if t_hit > 0 && t_hit < sensor.max_range && t_hit < closest_hit
                        closest_hit = t_hit;
                        hit_pt      = drone_pos + t_hit * ray_dir;
                    end
                end
            end

            if ~isempty(hit_pt)
                scan_points = [scan_points, hit_pt + 0.03 * randn(lidar_rng, 3, 1)]; %#ok<AGROW>
            end
        end
    end
end

% Maneuvering Target Kinematic Generator (4th-Order Central Finite Differences)
% tanh + log(cosh) se smooth maneuvers banaye hain taaki jerk explode na ho
function [r_tgt, dr_tgt, ddr_tgt, r_des, dr_des, ddr_des, psi_cmd, maneuver_label] = ...
         get_dynamic_target_kinematics(t, d_safe, p)
    dt_f      = 0.005;
    t_stencil = t + dt_f * [-2, -1, 0, 1, 2];
    pts_tgt   = zeros(3, 5);
    pts_des   = zeros(3, 5);

    for i = 1:5
        ti    = t_stencil(i);
        s_brk = 0.5 * (1 + tanh((ti - p.t_break) / 0.6)) - 0.5 * (1 + tanh((ti - (p.t_break + 3.0)) / 0.6));
        s_div = 0.5 * (1 + tanh((ti - p.t_dive)  / 0.6));
        s_brn = 0.5 * (1 + tanh((ti - p.t_burn)  / 0.6)) - 0.5 * (1 + tanh((ti - (p.t_burn + 3.5))  / 0.6));

        R_i = p.R_base - 0.5 * s_brk + 0.4 * s_brn;
        z_i = p.z_base - 1.6 * s_div + 0.30 * sin(0.5 * ti);

        delta_w_brk = 0.28 * (0.6 * log(cosh((ti - p.t_break)/0.6)) - 0.6 * log(cosh((ti - (p.t_break + 3.0))/0.6)));
        delta_w_brn = 0.20 * (0.6 * log(cosh((ti - p.t_burn)/0.6))  - 0.6 * log(cosh((ti - (p.t_burn + 3.5))/0.6)));
        theta_i     = p.w_base * ti + delta_w_brk + delta_w_brn;

        pts_tgt(:, i) = [R_i * cos(theta_i); R_i * sin(theta_i); z_i];

        delta_theta   = 2 * asin(min(d_safe / (2 * R_i), 0.95));
        theta_des     = theta_i - delta_theta;
        pts_des(:, i) = [R_i * cos(theta_des); R_i * sin(theta_des); z_i];
    end

    % 4th-order central difference stencil: hath se symbolic derivative nikalne se bacha liya!
    r_tgt   = pts_tgt(:, 3);
    dr_tgt  = (-pts_tgt(:,5) + 8*pts_tgt(:,4) - 8*pts_tgt(:,2) + pts_tgt(:,1)) / (12 * dt_f);
    ddr_tgt = (-pts_tgt(:,5) + 16*pts_tgt(:,4) - 30*pts_tgt(:,3) + 16*pts_tgt(:,2) - pts_tgt(:,1)) / (12 * dt_f^2);
    r_des   = pts_des(:, 3);
    dr_des  = (-pts_des(:,5) + 8*pts_des(:,4) - 8*pts_des(:,2) + pts_des(:,1)) / (12 * dt_f);
    ddr_des = (-pts_des(:,5) + 16*pts_des(:,4) - 30*pts_des(:,3) + 16*pts_des(:,2) - pts_des(:,1)) / (12 * dt_f^2);

    los     = r_tgt - r_des;
    psi_cmd = atan2(los(2), los(1));

    if t >= p.t_break && t < p.t_break + 3.0
        maneuver_label = 'HIGH-G BREAK TURN';
    elseif t >= p.t_dive && t < p.t_dive + 2.5
        maneuver_label = 'SPLIT-S DIVE';
    elseif t >= p.t_burn && t < p.t_burn + 3.5
        maneuver_label = 'AFTERBURNER SPRINT';
    else
        maneuver_label = 'CRUISE';
    end
end