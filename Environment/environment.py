import numpy as np
import gymnasium as gym
from typing import Dict
from AGV_dynamic import AGV_agent
from gymnasium.utils import seeding

class Core:
    def __init__(self, x:float, y:float, clockwise:bool, Gamma:float):
        self.x = x  # x coordinate of the vortex core  
        self.y = y  # y coordinate of the vortex core
        self.clockwise = clockwise # if the vortex direction is clockwise
        self.Gamma = Gamma  # circulation strength of the vortex core

class Obstacle:

    def __init__(self, x:float, y:float, r:float, p:float=1.0):

        self.x = x # x coordinate of the obstacle center
        self.y = y # y coordinate of the obstacle center
        self.r = r # radius of the obstacle
        self.p = p # probability of the obstacle appearing in the environment
    
    def generate_obstacle_points(self, num_points:int=20,target_parameters:dict=None)->np.ndarray:
        """Generate points around the obstacle for collision checking.

        Args:
            num_points (int, optional): Number of points to generate around the obstacle. Defaults to 20.
        Returns:
            np.ndarray: Array of shape (num_points, 2) containing the (x, y) coordinates of the points.
        """
        angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
        points = np.array([[self.x + self.r * np.cos(angle), self.y + self.r * np.sin(angle)] for angle in angles])
        return points



class AGVEnvironment(gym.Env):
    """The environment for AGV path planning task.
    Implements OpenAI Gym interface for reinforcement learning.

    """

    def __init__(self, learning_schedule:dict=None, continuous_action:bool=True, config_dict: dict = None):
        super(AGVEnvironment, self).__init__()

        # Config
        self.cfg = config_dict.copy() if config_dict else {}

        # AGV initial full state: [x, y, psi, u, v, r]
        init_state = np.zeros(6, dtype=float)
        self.AGV_number1 = AGV_agent(init_state)
        self.AGV_number1.set_AGV_size(2.5, 1.0)  # set AGV size (length, width)
        self.AGV_number1.set_Lidar_detection_distance(15*self.AGV_number1.agv_length)  # set LiDAR detection distance to fit environment scale
        self.Previous_AGV_state = init_state.copy()
        self.Previous_action = np.array([0.0, 0.0], dtype=float)  # [last_speed_acceleration, last_yaw_rate]
        self.Previous_Command=np.array([0.0, 0.0], dtype=float)  # [last_speed_command, last_heading_command]

        
        # ------------------------------
        # Environment parameters
        # ------------------------------
        # Environment Size and Positions
        self.map_size = (300, 300)
        self.target_position = (150, 150)
        self.target_radius = 5.0
        self.start_position = (30, 30)
        self.min_start_target_distance = 120.0
        self.obstacle_probability_schedule = None # schedules for curriculum learning
        self.success_probability_schedule = None # schedules for curriculum learning
        self.cumulative_path_distance = 0.0  # cumulative path distance traveled in current episode
        # Multi-map and state tracking
        if self.cfg:
            raw_n_maps = self.cfg.get('n_maps', self.cfg.get('N_maps', 200))
        else:
            raw_n_maps = 200
        try:
            self.N_maps = int(raw_n_maps)
        except (TypeError, ValueError):
            self.N_maps = 200
        self.N_maps = max(10, self.N_maps)
        self.N_maps_info = [[] for _ in range(self.N_maps)] # path info of each map
        self.map_states = ["in progress" for _ in range(self.N_maps)]  # tracking per-map episode state

        # Probability of path planning success and related parameters
        self.p_success = 0.9  # probability of successful path planning
        self.p_success_delta= 0.0  # probability range for calculating p_success
        self.p_success_range = (0.6, 0.99)
        self.path_success_prob=0.0 # actual success probability of the current path
        # Obstacles Parameters and LiDAR
        self.obstacle_nums = 0
        self.obstacle_radius_range = (5.0, 30.0)# obstacle radius range for eval
        self.obstacles=[]  # list of obstacles position and radius in the current map
        self.current_obstacle_prob_range = (0.1, 0.9)  # current obstacle probability range
        self.obstacle_maps = [[] for _ in range(self.N_maps)] # list of obstacles in each map of one episode
        self.multi_map_lidar_cache = [None for _ in range(self.N_maps)]  # cached LiDAR readings per map
        self.lidar_avg = None  # cached averaged LiDAR readings across all maps [avg_x, avg_y, hit_probability] per beam


        # ------------------------------
        # Action space
        # Continuous: [accel_command, yaw_rate_command]
        # Discrete: cartesian product of predefined arrays
        # ------------------------------
        self.continuous_action = continuous_action
        if self.continuous_action:
            self.action_space = gym.spaces.Box(
                low=np.array([
                    self.AGV_number1.speed_acceleration_min,
                    self.AGV_number1.yaw_rate_min
                ], dtype=np.float32),
                high=np.array([
                    self.AGV_number1.speed_acceleration_max,
                    self.AGV_number1.yaw_rate_max
                ], dtype=np.float32),
                dtype=np.float32
            )
        else:
            self.action_space = gym.spaces.MultiDiscrete([
                len(self.AGV_number1.speed_acceleration_action),
                len(self.AGV_number1.yaw_rate_action)
            ])

        # ------------------------------
        # Observation space (flattened to match _get_observation output)
        #  MATCHES model.py STRUCTURE (deterministic environment):
        #   [velocity(2), goal(2), current_lidar(48), dynamics_history(32)]
        # Total: 2 + 2 + 48 + 32 = 84 dims
        #
        # Key difference from deterministic env:
        #   - LiDAR third component: success_gap derived from averaged hit probability
        #   - Range: [-1, 1] representing residual success-rate margin
        # ------------------------------
        
        # History buffer for storing past states and actions
        self.history_length = self.cfg.get('history_length', 8)  # number of history steps to keep (8 frames  4 = 32 dims)
        
        map_w, map_h = self.map_size
        # Speed bounds
        u_low = self.AGV_number1.min_speed * 1.1
        u_high = self.AGV_number1.max_speed * 1.1
        v_bound = self.AGV_number1.max_speed * 1.5
        v_low, v_high = -v_bound, v_bound

        # Target relative position (body frame) max possible distance = map diagonal * 1.2 as margin
        max_target_range = np.sqrt(map_w ** 2 + map_h ** 2) * 1.2
        tgt_low = -max_target_range
        tgt_high = max_target_range

        # LiDAR dimension (expected to be 3 * N)
        lidar_dim = self.AGV_number1.compute_detection_dimension()
        assert lidar_dim % 3 == 0, "LiDAR dimension must be multiple of 3 (x, y, success_gap per beam)."
        beam_count = lidar_dim // 3
        det_range = float(getattr(self.AGV_number1.sensor, 'detection_distance', 100.0))

        # Current LiDAR bounds: [x, y, success_gap] for each beam
        # x, y: relative position in body frame [-det_range, det_range]
        # success_gap: [-1, 1]
        lidar_low_parts = []
        lidar_high_parts = []
        for _ in range(beam_count):
            lidar_low_parts.extend([-det_range, -det_range, -1.0])
            lidar_high_parts.extend([det_range, det_range, 1.0])
        lidar_low_arr = np.array(lidar_low_parts, dtype=np.float32)
        lidar_high_arr = np.array(lidar_high_parts, dtype=np.float32)

        # History data bounds: [accel_command, yaw_rate_command, speed_error, heading_error] * history_length
        history_low_parts = []
        history_high_parts = []
        for _ in range(self.history_length):
            history_low_parts.extend([
                self.AGV_number1.speed_acceleration_min,  # accel_command
                self.AGV_number1.yaw_rate_min,           # yaw_rate_command
                -self.AGV_number1.max_speed * 2.0,       # speed_error (can be negative)
                -np.pi,                                   # heading_error (normalized to [-, ])
            ])
            history_high_parts.extend([
                self.AGV_number1.speed_acceleration_max,  # accel_command
                self.AGV_number1.yaw_rate_max,           # yaw_rate_command
                self.AGV_number1.max_speed * 2.0,        # speed_error (can be positive)
                np.pi,                                    # heading_error (normalized to [-, ])
            ])
        history_low_arr = np.array(history_low_parts, dtype=np.float32)
        history_high_arr = np.array(history_high_parts, dtype=np.float32)

        # OBSERVATION STRUCTURE (matches model.py):
        # [velocity(2), goal(2), current_lidar(48), dynamics_history(32)]
        # Total: 2 + 2 + 48 + 32 = 84 dims
        obs_low = np.concatenate((
            np.array([u_low, v_low, tgt_low, tgt_low], dtype=np.float32),
            lidar_low_arr,
            history_low_arr
        )).astype(np.float32)
        obs_high = np.concatenate((
            np.array([u_high, v_high, tgt_high, tgt_high], dtype=np.float32),
            lidar_high_arr,
            history_high_arr
        )).astype(np.float32)

        self.observation_space = gym.spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # simulation parameters
        self.learning_schedule = learning_schedule
        if self.learning_schedule is not None:
            self.obstacle_probability_schedule = self.learning_schedule.get('obstacle_probability')
            if self.obstacle_probability_schedule:
                first_range = self.obstacle_probability_schedule[0]
                if isinstance(first_range, (list, tuple)) and len(first_range) == 2:
                    try:
                        self.current_obstacle_prob_range = (float(first_range[0]), float(first_range[1]))
                    except (TypeError, ValueError):
                        self.current_obstacle_prob_range = (1.0, 1.0)
            self.success_probability_schedule = self.learning_schedule.get('success_probability')
            if self.success_probability_schedule:
                first_success_range = self.success_probability_schedule[0]
                if isinstance(first_success_range, (list, tuple)) and len(first_success_range) == 2:
                    try:
                        lo, hi = float(first_success_range[0]), float(first_success_range[1])
                        lo = max(0.0, min(1.0, lo))
                        hi = max(lo, min(1.0, hi))
                        self.p_success_range = (lo, hi)
                        self.p_success = hi
                    except (TypeError, ValueError):
                        pass
        self.total_steps = 0
        self.control_dt = 0.5  # control time step
        self.current_episode_step = 0 # current step in the episode
        self.max_episode_steps = 6*(self.map_size[0] + self.map_size[1])/(self.AGV_number1.max_speed*self.control_dt)  # max steps per episode, calculated as three times the length of map width and height divided by max speed
        self.train_schedule_num = 0

        # Reward function parameters
        self.lambda_1 = 2.0  # weight for distance to target
        self.lambda_2 = 1.0  # weight for time penalty
        self.lambda_3 = 1.0  # weight for collision penalty
        self.lambda_4 = -0.5  # weight for heading_base_penalty
        self.lambda_5 = -1.0  # weight for heading_change_penalty

        self.collision_penalty = -50.0  # fixed penalty for collision
        self.goal_reward = 50.0  # reward for reaching the goal
        self.out_of_bounds_penalty = -20.0  # fixed penalty for going out of bounds
        self.hazard_zone_multiplier=5.0  # multiplier for AGV length to define hazard zone
        self.short_path_reward=3.0  # reward for taking a short path to the goal

        # Store baseline reward parameters for later dynamic adjustments
        self._reward_base_params = {
            "lambda_1": float(self.lambda_1),
            "lambda_2": float(self.lambda_2),
            "lambda_3": float(self.lambda_3),
            "lambda_4": float(self.lambda_4),
            "lambda_5": float(self.lambda_5),
            "goal_reward": float(self.goal_reward),
            "collision_penalty": float(self.collision_penalty),
            "hazard_zone_multiplier": float(self.hazard_zone_multiplier),
            "short_path_reward": float(self.short_path_reward),
        }
        self._reward_gap_state = 0.0  # smoothed success-rate gap (EMA)
        self._reward_gap_alpha = 0.2  # smoothing factor for EMA updates
        # RNG (will be initialized lazily or via seed())
        self._np_random = None
        self.rng = None  # numpy Generator
        self._seed_value = None

        # History buffer initialization (history_length already set above for observation_space)
        self.history_buffer = []  # will store list of history states
        self.history_buffer_size = 0  # current buffer size

        # Cache discrete action value arrays for easier decoding when in discrete mode
        if not self.continuous_action:
            self._accel_action_values = np.asarray(self.AGV_number1.speed_acceleration_action, dtype=float)
            self._yaw_rate_action_values = np.asarray(self.AGV_number1.yaw_rate_action, dtype=float)
            assert self._accel_action_values.ndim == 1 and self._yaw_rate_action_values.ndim == 1, "Discrete action arrays must be 1-D"
        
        # Scenario injection flags / storage
        self._scenario_loaded = False          # Whether a deterministic scenario has been injected
        self._loaded_scenario: dict | None = None  # Raw scenario dict (if provided)

    # -------------------------------------------------------------
    # Scenario injection & export helpers
    # -------------------------------------------------------------
    def apply_scenario(self, scenario: dict, *, strict: bool = True):
        """Inject a pre-generated (evaluation) scenario into the environment.

        Expected schema (keys):
            scenario_id (optional / kept in self._loaded_scenario only)
            start_position: [x, y] or (x, y)
            target_position: [x, y] or (x, y)
            initial_heading: float (radians)
            obstacles: list of {"x": float, "y": float, "r": float}

        Args:
            scenario (dict): Scenario dictionary (typically loaded from JSON).
            strict (bool): If True, raise ValueError on missing keys; else fill defaults.
        """
        required_keys = ["start_position", "target_position", "initial_heading", "obstacles", "p_success","n_maps","obstacle_spawn_mask"]
        for k in required_keys:
            if k not in scenario:
                if strict:
                    raise ValueError(f"Scenario missing required key: {k}")
                else:
                    # Provide minimal defaults if non-strict
                    if k == "start_position":
                        scenario[k] = self.start_position
                    elif k == "target_position":
                        scenario[k] = self.target_position
                    elif k == "initial_heading":
                        scenario[k] = 0.0
                    elif k == "obstacles":
                        scenario[k] = []
                    elif k == "p_success":
                        scenario[k] = self.p_success
                    elif k == "n_maps":
                        scenario[k] = self.N_maps
        
        # Assign start & target
        sx, sy = scenario["start_position"]
        tx, ty = scenario["target_position"]
        self.start_position = (float(sx), float(sy))
        self.target_position = (float(tx), float(ty))

        # Build obstacle objects
        N_map=scenario["n_maps"]
        self.N_maps = N_map
        self.obstacle_maps = [[] for _ in range(N_map)] # reset obstacle maps
        self.multi_map_lidar_cache = [None for _ in range(N_map)]  # reset LiDAR cache
        self.map_states = ["in progress" for _ in range(self.N_maps)]  # reset map states

        obs_list = []
        for o in scenario.get("obstacles", []):
            try:
                ox, oy, rr = float(o["x"]), float(o["y"]), float(o["r"])
                prob = float(o.get("p", 1.0))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"Invalid obstacle spec: {o} ({e})")
            obs_list.append(Obstacle(ox, oy, rr, prob))
        self.obstacles = obs_list
        self.obstacle_nums = len(obs_list)

        # Load obstacle_spawn_mask and construct obstacle_maps from scenario
        if "obstacle_spawn_mask" in scenario:
            spawn_mask = scenario["obstacle_spawn_mask"]
            self.obstacle_spawn_mask = np.array(spawn_mask, dtype=bool)
            
            # Reconstruct obstacle_maps from spawn_mask
            # spawn_mask shape: [n_maps, n_obstacles]
            for map_idx in range(N_map):
                map_obstacles = []
                if map_idx < len(spawn_mask):
                    for obs_idx, is_active in enumerate(spawn_mask[map_idx]):
                        if is_active and obs_idx < len(obs_list):
                            obs = obs_list[obs_idx]
                            map_obstacles.append(Obstacle(obs.x, obs.y, obs.r, obs.p))
                self.obstacle_maps[map_idx] = map_obstacles
        else:
            # Fallback: if no spawn_mask provided, use same obstacles in all maps
            self._sample_obstacle_maps(obstacles=self.obstacles, n_maps=self.N_maps)

        self.p_success = float(scenario["p_success"])

        # Store raw scenario for later export/reference
        self._scenario_loaded = True
        self._loaded_scenario = scenario.copy()

        # Prepare initial heading & reset AGV state (velocities zeroed) immediately so that
        # subsequent reset(eval_mode=True) can skip re-randomization.
        heading = float(scenario.get("initial_heading", 0.0))
        init_state = np.array([
            self.start_position[0],
            self.start_position[1],
            heading,
            0.0,
            0.0,
            0.0
        ], dtype=float)
        self.AGV_number1.reset_AGV_state(init_state)
        self.Previous_AGV_state = init_state.copy()
        self.Previous_action = np.array([0.0, 0.0], dtype=float)
        # Command is [speed, yaw]
        self.Previous_Command = np.array([self.Previous_AGV_state[3], self.Previous_AGV_state[2]], dtype=float)

    def export_current_scenario(self) -> dict:
        """Export the current (possibly injected or randomly generated) scenario as a dict.

        Returns:
            dict: scenario description.
        """
        current_state = self.AGV_number1.get_AGV_state()
        scenario_id = None
        if self._loaded_scenario and "scenario_id" in self._loaded_scenario:
            scenario_id = self._loaded_scenario["scenario_id"]
        return {
            "scenario_id": scenario_id,
            "start_position": list(self.start_position),
            "target_position": list(self.target_position),
            "initial_heading": float(current_state[2]),
            "sample_p_success": float(self.p_success),
            "obstacles": [
                {"x": o.x, "y": o.y, "r": o.r, "p": getattr(o, "p", 1.0)} for o in self.obstacles
            ]
        }

    def get_action_space(self):
        return self.action_space
    
    def get_observation_space(self):
        return self.observation_space
    
   # --------------------Single Map State checks -------------------- 
    def _check_collision(self, agv_state: np.ndarray, obstacles: list) -> bool:
        """Check if the AGV collides with any obstacles or map boundaries.

        Args:
            agv_state (np.ndarray): Current state of the AGV [x, y, psi, u, v, r].
            obstacles (list): List of Obstacle objects in the environment.
        Returns:
            bool: True if collision occurs, False otherwise.
        """

        if obstacles is None or len(obstacles) == 0:
            return False
        
        agv_x, agv_y = agv_state[0], agv_state[1]
        # Check collision with obstacles
        for obs in obstacles:
            dist = np.sqrt((agv_x - obs.x) ** 2 + (agv_y - obs.y) ** 2)
            if dist <= obs.r + self.AGV_number1.agv_length:  # considering AGV size as Boundary_limit
                return True
        return False

    def _check_map_boundaries(self, agv_state: np.ndarray) -> bool:
        """Check if the AGV is within map boundaries.

        Args:
            agv_state (np.ndarray): Current state of the AGV [x, y, psi, u, v, r].
        Returns:
            bool: True if out of bounds, False otherwise.
        """
        agv_x, agv_y = agv_state[0], agv_state[1]
        map_w, map_h = self.map_size
        if agv_x < 0 or agv_x > map_w or agv_y < 0 or agv_y > map_h:
            return True
        return False
    
    def _check_goal_reached(self, agv_state: np.ndarray) -> bool:
        """Check if the AGV has reached the target position.

        Args:
            agv_state (np.ndarray): Current state of the AGV [x, y, psi, u, v, r].
        Returns:
            bool: True if goal is reached, False otherwise.
        """
        agv_x, agv_y = agv_state[0], agv_state[1]
        target_x, target_y = self.target_position
        dist = np.sqrt((agv_x - target_x) ** 2 + (agv_y - target_y) ** 2)
        return dist <= self.target_radius

    def _check_reach_max_steps(self, current_episode_steps: int) -> bool:
        """Check if the maximum number of steps has been reached.

        Args:
            current_episode_steps (int): Current episode step number.
        Returns:
            bool: True if max steps reached, False otherwise.
        """
        return current_episode_steps >= self.max_episode_steps

    # --------------------Single Map Reward Components --------------------
    def _calc_approach_reward(self, prev_state: np.ndarray, current_state: np.ndarray) -> float:
        """calculate reward based on distance to target."""
        prev_x, prev_y = prev_state[0], prev_state[1]
        current_x, current_y = current_state[0], current_state[1]
        target_x, target_y = self.target_position
        prev_dist = np.sqrt((prev_x - target_x) ** 2 + (prev_y - target_y) ** 2)
        current_dist = np.sqrt((current_x - target_x) ** 2 + (current_y - target_y) ** 2)
        return self.lambda_1 * (prev_dist - current_dist)
    
    def _calc_time_penalty(self) -> float:
        """Calculate time penalty for each step."""
        return -self.lambda_2 * 1.0  # constant penalty per step
    
    def calc_single_beam_penalty(self, distance: float) -> float:
        """Calculate penalty for a single beam based on its detection distance.
        Uses exponential penalty function for rapid increase when very close to obstacles.
        
        Args:
            distance (float): Distance detected by the beam
            
        Returns:
            float: Penalty value for this beam (negative value)
        """
        # Define hazard zone parameters
        hazard_radius = self.hazard_zone_multiplier * self.AGV_number1.agv_length
        
        penalty = 0.0
        
        if distance >= hazard_radius:
            # No penalty beyond hazard zone
            penalty = 0.0
        elif distance >= 0:
            # Exponential penalty within hazard zone
            # Normalize distance to [0, 1] range within hazard zone
            distance_norm = distance / hazard_radius
            
            # Apply exponential decay: penalty increases rapidly as distance decreases
            # Use lambda_3 as the base penalty coefficient
            # Exponential parameter controls how rapidly penalty increases
            exp_param = 3.0  # Higher values = more rapid increase near obstacles
            
            # Calculate exponential penalty
            # When distance_norm = 1 (at hazard boundary): penalty  0
            # When distance_norm = 0 (at obstacle): penalty = max_penalty
            max_penalty = -self.lambda_3 * hazard_radius  # Maximum penalty at distance 0
            penalty = max_penalty * (1.0 - np.exp(-exp_param * (1.0 - distance_norm)))
            
        else:
            # Collision case (distance < 0, should not happen in normal operation)
            penalty = self.collision_penalty
            
        return penalty

    def _calc_obstacle_distance_penalty(self, agv_state: np.ndarray, obstacles: list) -> float:
        """Calculate penalty based on all LiDAR beam detections, averaged across all beams."""
        # Get LiDAR reflections to determine actual detected distances
        if len(obstacles) > 0:
            obstacles_array = np.array([[obs.x, obs.y, obs.r] for obs in obstacles])
        else:
            obstacles_array = np.empty((0, 3))
            
        lidar_readings = self.AGV_number1.get_LiDAR_reflections(obstacles_array)
        
        if len(lidar_readings) == 0:
            error_msg = "LiDAR readings are empty."
            raise ValueError(error_msg)
            
        agv_x, agv_y = agv_state[0], agv_state[1]
        total_penalty = 0.0
        beam_count = self.AGV_number1.sensor.num_beams
        
        # Calculate penalty for each beam
        for reading in lidar_readings:
            if len(reading) >= 3:
                if reading[2] > 0:  # hit_flag > 0 means obstacle detected
                    hit_x, hit_y = reading[0], reading[1]
                    dist = np.sqrt((hit_x - agv_x) ** 2 + (hit_y - agv_y) ** 2)
                
                    # Calculate penalty for this beam based on distance
                    beam_penalty = self.calc_single_beam_penalty(dist)*reading[2]
                    total_penalty += beam_penalty
        
        # Return average penalty across all beams
        return total_penalty / beam_count if beam_count > 0 else 0.0, lidar_readings

    
    def _calc_goal_reached_reward(self) -> float:
        return self.goal_reward

    def _calc_out_of_bounds_penalty(self) -> float:
        return self.out_of_bounds_penalty
    
    def _calc_heading_change_penalty(self, yaw_rate_command, previous_yaw_rate_command) -> float:
        """Calculate penalty based on change in heading command."""
        heading_base_penalty = self.lambda_4*yaw_rate_command * yaw_rate_command
        heading_change_penalty = self.lambda_5*np.abs(yaw_rate_command - previous_yaw_rate_command)
        yaw_rate_change = heading_base_penalty + heading_change_penalty
        return yaw_rate_change  # weight for heading change penalty

    # -----------------Multi Map LiDAR Handling --------------------
    def _get_multi_map_lidar_hit_probabilities(self) ->np.ndarray:
        """Return per-beam obstacle appearance probabilities across active multi-map realizations based on LiDAR readings."""
        multiply_map_readings=[]
        beam_count=self.AGV_number1.sensor.num_beams
        if beam_count <= 0:
            error_msg = "Beam count must be positive."
            raise ValueError(error_msg)
        active_maps = 0
        reflection_x_hit_sum = np.zeros(beam_count, dtype=np.float32)
        reflection_x_no_hit = np.zeros(beam_count, dtype=np.float32)
        reflection_y_hit_sum = np.zeros(beam_count, dtype=np.float32)
        reflection_y_no_hit = np.zeros(beam_count, dtype=np.float32)
        reflection_hit_sum = np.zeros(beam_count, dtype=np.float32)
        if self.multi_map_lidar_cache is None or len(self.multi_map_lidar_cache) == 0:
            error_msg = "Multi-map LiDAR cache is empty or uninitialized."
            raise ValueError(error_msg)

        for idx, lidar_readings in enumerate(self.multi_map_lidar_cache):
            if idx >= len(self.map_states):
                break
            if lidar_readings is not None and self.map_states[idx] == "in progress":
                active_maps += 1
                for beam_idx in range(beam_count):
                    reflection_x, reflection_y, hit_flag = lidar_readings[beam_idx]
                    if hit_flag <= 0:
                        reflection_x_no_hit[beam_idx] = reflection_x # not hit, reflection at max range
                        reflection_y_no_hit[beam_idx] = reflection_y # not hit, reflection at max range
                    else:
                        reflection_x_hit_sum[beam_idx] += reflection_x 
                        reflection_y_hit_sum[beam_idx] += reflection_y
                        reflection_hit_sum[beam_idx] += hit_flag
        
        if active_maps > 0:
            reflection_x_avg=0.0
            reflection_y_avg=0.0
            reflection_hit_avg=0.0
            for beam_idx in range(beam_count):
                if reflection_hit_sum[beam_idx] > 0: # exit hits in any map
                    reflection_x_avg = reflection_x_hit_sum[beam_idx] / reflection_hit_sum[beam_idx] 
                    reflection_y_avg = reflection_y_hit_sum[beam_idx] / reflection_hit_sum[beam_idx] 
                    reflection_hit_avg= reflection_hit_sum[beam_idx] / active_maps
                else: 
                    reflection_x_avg = reflection_x_no_hit[beam_idx]
                    reflection_y_avg = reflection_y_no_hit[beam_idx]
                    reflection_hit_avg = 0.0
                multiply_map_readings.append((reflection_x_avg, reflection_y_avg, reflection_hit_avg))
        else:
            # no active maps, return no obstacles detected
            obstacles_array = []
            multiply_map_readings = self.AGV_number1.get_LiDAR_reflections(obstacles_array)

        return np.asarray(multiply_map_readings, dtype=np.float32)  # (B,3) expected

    # -----------------Multi Map Stats Update and Reward Calculation --------------------
    def _update_multi_map_lidar_cache(self):
        """Update LiDAR readings cache for all maps based on current AGV state.
        
        This method populates self.multi_map_lidar_cache with LiDAR readings for each map,
        and then computes the averaged readings (self.lidar_avg) for use in observations.
        
        Should be called:
        - In reset() after generating obstacle_maps and initializing AGV state
        - Can be called in step() if needed (currently handled by penalty calculation)
        """
        agv_state = self.AGV_number1.get_AGV_state()
        
        # Populate cache for all maps
        for idx, obstacles in enumerate(getattr(self, "obstacle_maps", [])):
            if idx >= len(self.map_states) or idx >= len(self.multi_map_lidar_cache):
                break
            
            # Only compute LiDAR for active maps to save computation
            if self.map_states[idx] == "in progress":
                if obstacles is None or len(obstacles) == 0:
                    obstacles_array = np.empty((0, 3))
                else:
                    obstacles_array = np.array([[obs.x, obs.y, obs.r] for obs in obstacles])
                
                lidar_readings = self.AGV_number1.get_LiDAR_reflections(obstacles_array)
                self.multi_map_lidar_cache[idx] = lidar_readings
            else:
                # Keep None for inactive maps (they won't be used in averaging)
                self.multi_map_lidar_cache[idx] = None
        
        # Compute averaged LiDAR readings across all active maps
        # This updates self.lidar_avg which is used by _get_observation()
        self.lidar_avg = self._get_multi_map_lidar_hit_probabilities()

    def _check_multi_map_collision(self, agv_state: np.ndarray) -> bool:
        """Check for collisions across all maps and update map states accordingly. Return True if any new collisions occurred."""
        self.new_collision_maps = 0
        self.new_collision_map_indices = []  # Store indices of newly collided maps
        for idx, obstacles in enumerate(getattr(self, "obstacle_maps", [])):
            if idx >= len(self.map_states):
                break
            if self.map_states[idx] != "in progress":
                continue
            if self._check_collision(agv_state, obstacles):
                self.map_states[idx] = "collision"
                self.new_collision_maps += 1
                self.new_collision_map_indices.append(idx)  # Record the index

        # return all(state == "collision" for state in self.map_states)
        return True if self.new_collision_maps > 0 else False
    
    def _calc_multi_map_collision_penalty(self, agv_state: np.ndarray) -> tuple[float, float, bool]:
        """Calculate collision penalty based on whether remaining success rate meets target.
        
        Simplified logic:
        - If after collision, remaining achievable success rate >= target: collision is affordable (no penalty, continue)
        - If after collision, remaining achievable success rate < target: collision is fatal (full penalty, terminate)
        
        Args:
            agv_state (np.ndarray): Current AGV state [x, y, psi, u, v, r]
            
        Returns:
            tuple[float, float, bool]: 
                - collision_penalty: Penalty value (negative float or 0.0)
                - max_achievable_rate_after: Maximum success rate still achievable after collision
                - should_terminate: True if episode should terminate due to unaffordable collision
        """
        # Calculate max achievable rate after collision
        # Note: _check_multi_map_collision() has already updated map_states to mark collided maps
        max_achievable_rate_after = self._cal_max_expected_success_rate()
        sample_success_rate = float(getattr(self, "p_success", 1.0))
        
        if self.new_collision_maps <= 0:
            # No new collisions occurred in this step
            return 0.0, max_achievable_rate_after, False
        
        # Check if collision is affordable: 
        # - If max_achievable_rate_after >= p_success: we can still reach target success rate (affordable)
        # - If max_achievable_rate_after < p_success: target is now impossible (fatal)
        
        tolerance = 1e-3  # Small tolerance for floating point comparison
        collision_success_rate_gap = max_achievable_rate_after - sample_success_rate

        if collision_success_rate_gap >= -tolerance:
            # Collision is affordable: we can still reach target success rate
            # No penalty, allow agent to continue
            return 0.0, max_achievable_rate_after, False
        else:
            # Collision is fatal: target success rate is now impossible to achieve
            # Apply full penalty and terminate episode
            return self.collision_penalty, max_achievable_rate_after, True
    
    def _calc_obstacle_distance_penalty_multi_maps(self, agv_state: np.ndarray, obstacle_maps: list[list[Obstacle]] | None = None) -> tuple[float, list, list]:
        """Compute obstacle distance penalty across multiple maps with dynamic scaling based on success probability impact.
        
        This method ensures consistency with observation by using the same averaged LiDAR readings from 
        _get_multi_map_lidar_hit_probabilities() to calculate penalties.
        
        The penalty is scaled based on whether hitting the obstacle would affect the ability to reach target success rate:
        - When max_expected_success_rate - index > p_success: penalty is reduced (hitting this obstacle still allows reaching goal)
        - When max_expected_success_rate - index < p_success: penalty is normal or increased (need to avoid this obstacle)
        
        Args:
            agv_state (np.ndarray): Current AGV state [x, y, psi, u, v, r]
            obstacle_maps (list[list[Obstacle]] | None): List of obstacle maps, defaults to self.obstacle_maps
            
        Returns:
            tuple[float, list, list]: (Scaled obstacle distance penalty, list of per-beam success_rate_gaps, list of per-beam average penalties)
        """
        maps = obstacle_maps if obstacle_maps is not None else getattr(self, "obstacle_maps", [])
        if not maps:
            return 0.0, [], []

        #  Calculate current max expected success rate (pre-collision)
        # Called BEFORE _check_multi_map_collision() updates map_states
        # This represents "how much budget do we have BEFORE this potential collision"
        max_expected_success_rate = self._cal_max_expected_success_rate()
        sample_success_rate = float(getattr(self, "p_success", 1.0))
        
        # Reset LiDAR cache and collect readings for all maps
        self.multi_map_lidar_cache = [None for _ in range(self.N_maps)]
        
        active_maps = 0
        # First pass: collect LiDAR readings for all maps
        for map_idx, obs_list in enumerate(maps):
            if map_idx >= len(self.map_states) or map_idx >= len(self.multi_map_lidar_cache):
                continue
            if self.map_states[map_idx] != "in progress":
                continue
                
            active_maps += 1
            
            # Get LiDAR readings for this map
            if len(obs_list) > 0:
                obstacles_array = np.array([[obs.x, obs.y, obs.r] for obs in obs_list])
            else:
                obstacles_array = np.empty((0, 3))
            
            lidar_readings = self.AGV_number1.get_LiDAR_reflections(obstacles_array)
            self.multi_map_lidar_cache[map_idx] = lidar_readings
        
        if active_maps == 0:
            return 0.0, [], []
        
        # Get averaged LiDAR readings (consistent with observation)
        # Returns: (B, 3) array with [avg_x, avg_y, hit_probability] for each beam
        # Cache this result for reuse in observation calculation
        self.lidar_avg = self._get_multi_map_lidar_hit_probabilities()
        
        if self.lidar_avg.ndim != 2 or self.lidar_avg.shape[1] < 3:
            return 0.0, [], []
        
        beam_count = self.lidar_avg.shape[0]
        agv_x, agv_y = agv_state[0], agv_state[1]
        
        # Initialize debug info storage
        success_rate_gap = [None for _ in range(beam_count)]
        avg_beam_penalties = [0.0 for _ in range(beam_count)]
        
        # Second pass: calculate penalties using averaged positions
        scaled_penalty = 0.0
        
        for beam_idx in range(beam_count):
            avg_x, avg_y, index = self.lidar_avg[beam_idx]
            
            # Calculate success rate gap after potential collision
            beam_success_rate_gap = max_expected_success_rate - index*max_expected_success_rate - sample_success_rate
            success_rate_gap[beam_idx] = beam_success_rate_gap
            
            # Calculate penalty based on average distance and hit probability
            # This ensures consistency: penalty is calculated from the same (avg_x, avg_y, index) as observation

            # Simple binary penalty logic based on success rate gap
            #if beam_success_rate_gap >= 0 means agent can afford to hit this obstacle
            if beam_success_rate_gap >= 0-1e-3: 
                # Can afford to hit this obstacle, set penalty to 0
                beam_final_penalty = 0.0
                avg_beam_penalty = 0.0
            else:
                # Cannot afford to hit this obstacle, keep full penalty like single map case
                dist = np.sqrt((avg_x - agv_x) ** 2 + (avg_y - agv_y) ** 2)
                avg_beam_penalty = self.calc_single_beam_penalty(dist) 
                beam_final_penalty = avg_beam_penalty
            
            avg_beam_penalties[beam_idx] = avg_beam_penalty
            # Accumulate penalty for this beam
            scaled_penalty += beam_final_penalty
        
        # Return average scaled penalty across all beams, per-beam success rate gaps, and per-beam average penalties
        return (scaled_penalty / beam_count if beam_count > 0 else 0.0, success_rate_gap, avg_beam_penalties)

    def _calc_short_path_reward(self, agv_state: np.ndarray, actual_success_rate: float) -> float:
        """Calculate reward for following the shortest path to the target."""
        # Calculate distance to target
        target_x, target_y = self.target_position
        start_x, start_y = self.start_position
        start_to_target_distance = np.sqrt((target_x - start_x) ** 2 + (target_y - start_y) ** 2)-self.target_radius
        start_to_target_distance = max(0.0, start_to_target_distance)  # Ensure non-negative

        
        # Actual path distance calculation based on the trajectory waypoints buffer
        if self.cumulative_path_distance>=0.0:
            path_efficiency = (self.cumulative_path_distance)/(start_to_target_distance*1.1 + 1e-3)   # Avoid division by zero
        else:
            path_efficiency = 0.0  #
            error_msg = "Cumulative path distance is negative, which is invalid."
            raise ValueError(error_msg)

        # Note: path_efficiency >= 1.0 always (actual path >= straight-line distance)
        # Set threshold > 1.0 to allow reasonable deviation while rewarding near-optimal paths
        efficiency_threshold = 1.0  # Allow 10% deviation as acceptable baseline
        # Reward near-optimal paths (efficiency < 1.1): positive reward
        # Penalize excessive detours (efficiency > 1.1): negative reward
        short_path_scale = (efficiency_threshold - path_efficiency)*100 

        # Note: success_rate_scale is removed because actual_success_rate is heavily
        # influenced by environment randomness (obstacle distribution) rather than
        # agent's policy quality. Success rate constraint is already enforced through:
        # 1. _calc_multi_map_collision_penalty: real-time check if collision is affordable
        # 2. _calc_multi_map_goal_reached_reward: reward based on achieved success rate
        # Penalizing final success_rate would unfairly punish agent for difficult maps.
        success_rate_scale = 1.0  # No scaling based on success rate

        final_reward = self.short_path_reward*short_path_scale 
        
        return final_reward

    def _restore_base_reward_params(self) -> None:
        """Reset reward-related weights to their baseline configuration."""
        base_params = getattr(self, "_reward_base_params", None)
        if not base_params:
            return
        for key, value in base_params.items():
            setattr(self, key, float(value))

    def _adjust_reward_weights(self, max_achievable_rate: float, sample_success_rate: float) -> None:
        """Dynamically adjust reward weights based on success-rate gap.

        Args:
            max_achievable_rate (float): Upper bound on success rate under current map states.
            sample_success_rate (float): Target success rate sampled for this episode.
        """
        base_params = getattr(self, "_reward_base_params", None)
        if not base_params:
            return

        max_achievable_rate = float(np.clip(max_achievable_rate, 0.0, 1.0))
        sample_success_rate = float(np.clip(sample_success_rate, 0.0, 1.0))
        tolerance = max(getattr(self, "p_success_delta", 0.0), 1e-3)

        #scale factor g based on success rate gap
        #g=1+ (1- sample_success_rate )/a

        def scale_factor(scale_a=1.0, scale_b=0.0, scale_c=0.0) -> float:
            scale_factor_g = 1.0 + (sample_success_rate - 1.0) / scale_a
            if max_achievable_rate > sample_success_rate - tolerance:
                scale_factor_f = np.exp((max_achievable_rate - sample_success_rate) * scale_b)
            elif max_achievable_rate < sample_success_rate - tolerance:
                scale_factor_f = np.exp((max_achievable_rate - sample_success_rate) * scale_c)
            else:
                scale_factor_f = 1.0
            return scale_factor_g * scale_factor_f

        # update parameter and reward 
        # new_parameter= old_parameter * scale_factor


        # lambda_1 scale factor to [1.0, 3.0]*exp^(delta_success*0.5)
        self.lambda_1 = base_params["lambda_1"]*scale_factor(-0.5, 0.5)

        # lambda_2 scale factor to [1.0, 3.0]*exp^(delta_success*0.5)
        self.lambda_2 = base_params["lambda_2"]*scale_factor(-0.5, 0.5)

        # lambda_3 scale factor to [0.1, 1]
        self.lambda_3 = base_params["lambda_3"]*scale_factor(10/9, -2, -0.2)

        # lambda_4 scale factor to [0.5, 1.0]
        self.lambda_4 = base_params["lambda_4"]*scale_factor(2, 0)

        # lambda_5 scale factor to [0.5, 1.0]
        self.lambda_5 = base_params["lambda_5"]*scale_factor(2, 0)

        # collision_penalty scale factor to [0.1, 1.0]*exp^(delta_success*1.0)
        self.collision_penalty = base_params["collision_penalty"]*scale_factor(10/9, -2, -0.2)

        # hazard zone multiplier scale factor to [0.1, 1]
        self.hazard_zone_multiplier = base_params["hazard_zone_multiplier"]*scale_factor(10/9, -1)

    def _calc_success_prob_reward(self, path_success_prob: float) -> float:
        """calculate success probability reward based on sample success probability and real success probability."""
        k=5.0
        sample_success_prob = float(getattr(self, "p_success", 1.0))
        path_success_prob = max(0.0, min(1.0, path_success_prob))
        if path_success_prob >= sample_success_prob:
            reward_scale=1.0
        else:
            reward_scale =np.exp(-k * np.maximum(0, np.abs(path_success_prob - sample_success_prob) - self.p_success_delta)) 
        # reward_scale =np.exp(-k * np.maximum(0, np.abs(path_success_prob - sample_success_prob) - self.p_success_delta)) 
        return self.goal_reward * reward_scale

    def _calc_multi_map_goal_reached_reward(self, agv_state: np.ndarray) -> tuple[float, float]:
        """calculate goal reached reward based on multi-map states."""
        self.new_goal_reached_maps = 0
        for idx, state in enumerate(self.map_states):
            if state == "in progress":
                if self._check_goal_reached(agv_state):
                    self.map_states[idx] = "goal"
                    self.new_goal_reached_maps += 1

        self.path_success_prob = self.new_goal_reached_maps / self.N_maps if self.N_maps > 0 else 0.0
        goal_reached_reward = self._calc_success_prob_reward(self.path_success_prob) if self.new_goal_reached_maps > 0 else 0.0

        return goal_reached_reward, self.path_success_prob
    
    def _calc_maximum_achievable_success_rate(self) -> float:
        """Calculate the maximum achievable success rate across all maps."""
        self.new_in_progress_maps = 0
        if self.N_maps == 0:
            return 0.0
        else:
            for idx, state in enumerate(self.map_states):
                if state == "in progress" or state == "goal": # when goal reached, the maximum achievable success rate equals to the real success rate
                    self.new_in_progress_maps += 1
        return self.new_in_progress_maps / self.N_maps

    def _mark_multi_maps_out_of_bounds(self):
        """Mark every map as out of bounds (used when global trajectory leaves map)."""
        for idx, state in enumerate(self.map_states):
            if state == "in progress":
                self.map_states[idx] = "out_of_bounds"
    
    def _mark_multi_map_max_steps_exceeded(self):
        """Mark maps that have max steps reached."""
        for idx, state in enumerate(self.map_states):
            if state == "in progress":
                self.map_states[idx] = "max_steps_reached"

    def _get_map_state_counts(self) -> dict[str, int]:
        """Return a count of per-map states for convenience."""
        counts = {
            "in progress": 0,
            "collision": 0,
            "goal": 0,
            "out_of_bounds": 0,
        }
        for state in self.map_states:
            if state in counts:
                counts[state] += 1
        return counts
    

    # -----------------Observation Construction--------------------
    def update_Lidar_history_buffer(self, lidar_world: np.ndarray, agv_state: np.ndarray):
        """Update the LiDAR history buffer with current readings, converting from world to body frame.
        
        Args:
            lidar_world (np.ndarray): LiDAR readings in world frame, shape (N, 3) with [x_world, y_world, hit_probability]
            agv_state (np.ndarray): Current AGV state [x, y, psi, u, v, r]
        """
        # Extract AGV position and heading
        x, y, psi = agv_state[0], agv_state[1], agv_state[2]
        
        # Convert to body frame
        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)
        rel = lidar_world[:, :2] - np.array([x, y], dtype=np.float32)
        rot_x = cos_psi * rel[:, 0] + sin_psi * rel[:, 1]
        rot_y = -sin_psi * rel[:, 0] + cos_psi * rel[:, 1]
        hit = lidar_world[:, 2]
        lidar_body = np.stack((rot_x, rot_y, hit), axis=1).astype(np.float32)
        
        # Update buffer with body frame LiDAR
        if self.lidar_history_buffer_size == 0:
            # Initialize buffer with copies of the current readings
            for _ in range(self.lidar_history_length):
                self.lidar_history_buffer.append(lidar_body.copy())
                self.lidar_history_buffer_size += 1

        self.lidar_history_buffer.append(lidar_body)
        if len(self.lidar_history_buffer) > self.lidar_history_length:
            self.lidar_history_buffer.pop(0)
            self.lidar_history_buffer_size = self.lidar_history_length
    
    def update_success_rate_history_buffer(self,current_success_rate: float):
        """Update the success rate history buffer with the current success rate."""
        if self.success_rate_history_buffer_size == 0:
            # Initialize buffer with copies of the current success rate
            for _ in range(self.success_rate_history_length):
                self.success_rate_history_buffer.append(current_success_rate-self.p_success)
                self.success_rate_history_buffer_size += 1

        self.success_rate_history_buffer.append(current_success_rate-self.p_success)
        if len(self.success_rate_history_buffer) > self.success_rate_history_length:
            self.success_rate_history_buffer.pop(0)
            self.success_rate_history_buffer_size = self.success_rate_history_length

    def _update_history_buffer(self, current_agv_state: np.ndarray, current_action: np.ndarray, current_command: np.ndarray):
        """Update the history buffer with current state, action and command information.
        
        Args:
            current_agv_state (np.ndarray): Current AGV state [x, y, psi, u, v, r]
            current_action (np.ndarray): Current action [accel_command, yaw_rate_command]
            current_command (np.ndarray): Current command [speed_command, heading_command]
        """
        x, y, psi, u, v, r = current_agv_state
        accel_command, yaw_rate_command = current_action
        speed_command, heading_command = current_command
        
        # Calculate errors between commands and actual state
        speed_error = speed_command - u  # difference between commanded and actual speed
        heading_error = self._normalize_angle_error(heading_command - psi)  # difference between commanded and actual heading
        
        # Create history entry with the specified structure
        history_entry = [
            float(x), float(y), float(psi), float(u), float(v), float(r),  # AGV state
            float(accel_command), float(yaw_rate_command),  # action commands
            float(speed_command), float(heading_command),  # target commands
            float(speed_error), float(heading_error)  # tracking errors
        ]
        
        # If this is the first entry, fill the buffer with copies of the current state
        # but with zero commands and errors (simulating no previous commands)
        if self.history_buffer_size == 0:
            # Create initial history entry with zero commands and errors
            initial_entry = [
                float(x), float(y), float(psi), float(u), float(v), float(r),  # AGV state (same as current)
                0.0, 0.0,  # zero action commands
                float(u), float(psi),  # target commands same as current state (no command change)
                0.0, 0.0   # zero tracking errors
            ]
            
            # Fill the entire buffer with the initial entry
            for _ in range(self.history_length):
                self.history_buffer.append(initial_entry.copy())
                self.history_buffer_size += 1
        
        # Add current entry to buffer (FIFO queue)
        self.history_buffer.append(history_entry)
        self.history_buffer_size += 1
        
        # Maintain buffer size limit
        if self.history_buffer_size > self.history_length:
            self.history_buffer.pop(0)  # Remove oldest entry
            self.history_buffer_size = self.history_length
    
    def _normalize_angle_error(self, angle_error: float) -> float:
        """Normalize angle error to [-, ] range for proper heading error calculation."""
        return (angle_error + np.pi) % (2 * np.pi) - np.pi
    
    def _reset_history_buffer(self):
        """Reset the history buffer to empty state."""
        self.history_buffer = []
        self.history_buffer_size = 0
        self.lidar_history_buffer = []
        self.lidar_history_buffer_size = 0
        self.success_rate_history_buffer= []
        self.success_rate_history_buffer_size = 0

    def _get_history_state(self, history_step: int) -> np.ndarray:
        """Return the history state at a specific step as a flat array.

        Structure (float32):
            [prev_x, prev_y, prev_psi, prev_u, prev_v, prev_r, last_accel_command, last_yaw_rate_command,last_speed_command, last_heading_command,last_speed_error,last_heading_error]
        
        Args:
            history_step (int): Step index (0 = most recent, 1 = one step back, etc.)
            
        Returns:
            np.ndarray: History state vector, or zeros if step not available
        """
        if history_step < 0:
            raise ValueError(f"history_step must be non-negative, got {history_step}")
        
        if history_step >= self.history_buffer_size or self.history_buffer_size == 0:
            # Return zeros if requested step is not available
            return np.zeros(12, dtype=np.float32)  # 12 elements as specified in structure
        
        # Get history from buffer (most recent is at the end)
        buffer_index = self.history_buffer_size - 1 - history_step
        history = self.history_buffer[buffer_index]
        return np.array(history, dtype=np.float32)
    
    def get_full_history_buffer(self) -> np.ndarray:
        """Get the entire history buffer as a 2D array.
        
        Returns:
            np.ndarray: Shape (history_buffer_size, 12) containing all history states
        """
        if self.history_buffer_size == 0:
            return np.zeros((0, 12), dtype=np.float32)
        
        return np.array(self.history_buffer, dtype=np.float32)
    # --------------------Observation  --------------------
    def _cal_max_expected_success_rate(self) -> float:
        """Calculate the maximum expected success rate based on current path."""
        In_progress_map_nums = sum(1 for state in self.map_states if state == "in progress" or state == "goal")
        max_expected_success_rate = In_progress_map_nums / self.N_maps if self.N_maps > 0 else 0.0
        return max_expected_success_rate

    def _get_observation(self) -> np.ndarray:
        """Return flattened body-frame observation matching deterministic environment structure.

        Structure (float32) - MATCHES model.py expectations:
            [u, v, target_body_x, target_body_y, (x_b1, y_b1, success_gap1), ..., (x_bN, y_bN, success_gapN), history_data]
        Total length = 4 + 3 * num_beams + history_length * 4 = 4 + 48 + 32 = 84 dims

        History data structure (time order t-K to t-1):
            [accel_cmd_t-K, yaw_rate_cmd_t-K, speed_err_t-K, heading_err_t-K, ..., 
             accel_cmd_t-1, yaw_rate_cmd_t-1, speed_err_t-1, heading_err_t-1]

        Key differences from deterministic environment:
            - LiDAR third component: success_gap = max_expected_success_rate * (1 - hit_probability) - sample_success_rate
            - In deterministic env: binary hit flag (0 or 1)
            - In uncertain env: success_gap indicates whether hitting this obstacle is affordable
              * Positive gap: can afford to hit (remaining success rate still meets target)
              * Negative gap: cannot afford to hit (would make target success rate impossible)

        Notes:
            - LiDAR reflections provided by AGV_agent are in world frame as [x, y, hit_probability].
            - We translate & rotate them into the body frame (heading-aligned frame) using
              rotation of -psi (equivalently multiplying by [[cos, sin], [-sin, cos]]).
            - History buffer is always full (pre-filled on initialization) ensuring fixed output dimension.
            - success_gap aligns with penalty calculation logic in _calc_obstacle_distance_penalty_multi_maps
        """
        agv_state = self.AGV_number1.get_AGV_state()  # [x, y, psi, u, v, r]
        x, y, psi, u, v, _ = agv_state

        # Target relative position in world frame
        tx, ty = self.target_position
        dx = tx - x
        dy = ty - y

        # Rotation components (use psi directly; rotating world->body = rotate by -psi)
        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)

        # World -> body rotation for a vector (dx, dy):
        # x_b =  cos*dx + sin*dy
        # y_b = -sin*dx + cos*dy
        target_body_x = cos_psi * dx + sin_psi * dy
        target_body_y = -sin_psi * dx + cos_psi * dy

        # LiDAR reflections (world frame points + hit probability)
        # Use averaged LiDAR readings from multi-map: (avg_x, avg_y, hit_probability)
        # hit_probability = fraction of maps where this beam detects an obstacle
        if not hasattr(self, "lidar_avg") or self.lidar_avg is None:
            self.lidar_avg = self._get_multi_map_lidar_hit_probabilities()

        lidar_arr = np.asarray(self.lidar_avg, dtype=np.float32)  # (B,3) expected: [x, y, hit_prob]
        if lidar_arr.ndim != 2 or lidar_arr.shape[1] < 3:
            # Fallback: produce empty placeholder if unexpected shape
            print(f"Error: unexpected LiDAR shape {lidar_arr.shape}, expected (N, 3)")
            raise ValueError(f"LiDAR data has invalid shape: {lidar_arr.shape}, expected (N, 3)")

        # Calculate max expected success rate and sample success rate
        max_expected_success_rate = self._cal_max_expected_success_rate()
        sample_success_rate = float(getattr(self, "p_success", 1.0))

        # Relative vectors in world frame
        rel = lidar_arr[:, :2] - np.array([x, y], dtype=np.float32)
        # Rotate to body frame
        rot_x = cos_psi * rel[:, 0] + sin_psi * rel[:, 1]
        rot_y = -sin_psi * rel[:, 0] + cos_psi * rel[:, 1]
        
        # Calculate success_gap for each beam instead of using hit_prob directly
        # For each beam i: success_gap_i = max_expected_success_rate * (1 - hit_prob_i) - sample_success_rate
        # Interpretation: expected residual success rate if the agent traverses beam i's direction
        # ((1 - hit_prob_i) * max_expected_success_rate), minus the target threshold (sample_success_rate).
        #   - success_gap_i >= 0: can afford to hit (remaining success rate still meets target)
        #   - success_gap_i < 0: cannot afford to hit (would make target success rate impossible)
        # This matches the logic in _calc_obstacle_distance_penalty_multi_maps
        hit_prob = lidar_arr[:, 2]  # hit probability from averaged LiDAR for each beam
        beam_success_gap = max_expected_success_rate - hit_prob * max_expected_success_rate - sample_success_rate  # element-wise operation

        lidar_body = np.stack((rot_x, rot_y, beam_success_gap), axis=1).astype(np.float32)

        obs = np.concatenate((
            np.array([u, v, target_body_x, target_body_y], dtype=np.float32),
            lidar_body.reshape(-1)
        )).astype(np.float32)
        
        # Add history buffer information: [last_accel_command, last_yaw_rate_command, last_speed_error, last_heading_error]
        # Stacked in time order from old to new: [t-K, ..., t-2, t-1]
        # Always extract exactly history_length entries (buffer is always full due to pre-filling)
        history_commands_errors = []
        # Extract from oldest to newest (time order: t-K to t-1)
        for i in range(self.history_length):
            history_entry = self.history_buffer[i]  # buffer[0] is oldest, buffer[-1] is newest
            # Extract: [last_accel_command, last_yaw_rate_command, last_speed_error, last_heading_error]
            # From structure: [x, y, psi, u, v, r, accel_cmd, yaw_rate_cmd, speed_cmd, heading_cmd, speed_error, heading_error]
            #                 [0, 1, 2,   3, 4, 5, 6,        7,           8,         9,           10,         11]
            cmd_error_data = [
                history_entry[6],   # last_accel_command
                history_entry[7],   # last_yaw_rate_command  
                history_entry[10],  # last_speed_error
                history_entry[11]   # last_heading_error
            ]
            history_commands_errors.extend(cmd_error_data)
        
        # Convert to numpy array and concatenate with main observation
        history_array = np.array(history_commands_errors, dtype=np.float32)
        obs = np.concatenate((obs, history_array)).astype(np.float32)
        
        return obs
    # --------------------Start/Target Generation --------------------
    def _generate_start_and_target_positions(self,minimal_distance: float,random_flag: bool = True,random_seed: int = 42,) -> tuple[tuple[float, float], tuple[float, float], dict]:
        """
        Generate start and target positions inside a safe rectangle contracted by `margin`.
        Returns a 3-tuple (start, target, flag).

        Args:
            minimal_distance (float): Minimum required distance between start and target.
            random_flag (bool): If False, return existing start/target without sampling.
            random_seed (int): Seed used when internal RNG is not initialized.

        Returns:
            tuple:
                - start (tuple[float, float]): Start position (x, y).
                - target (tuple[float, float]): Target position (x, y).
                - flag (dict): {"ok": bool|None, "error": str|None}
        """
        # Initialize status flag
        self.flag = {"ok": None, "error": None}

        # Non-random branch: return existing start/target
        if not random_flag:
            if not hasattr(self, "start_position") or not hasattr(self, "target_position"):
                self.flag = {
                    "ok": False,
                    "error": "random_flag=False but start/target not provided in the environment.",
                }
                raise RuntimeError(
                    "[Start/Target] random_flag=False but start/target not provided in the environment."
                )
            self.flag = {"ok": True, "error": None}
            return tuple(self.start_position), tuple(self.target_position), self.flag

        map_w, map_h = self.map_size

        # Safe rectangle margin
        margin = 10.0 * 2.5
        margin = max(0.0, margin)
        if margin * 2.0 >= map_w or margin * 2.0 >= map_h:
            self.flag = {"ok": False, "error": f"margin={margin:.2f} too large; safe region is empty."}
            raise RuntimeError(f"[Start/Target] margin={margin:.2f} too large; safe region is empty.")

        # Effective region [x0, x1] x [y0, y1]
        x0, x1 = margin, map_w - margin
        y0, y1 = margin, map_h - margin
        eff_w, eff_h = (x1 - x0), (y1 - y0)
        if eff_w <= 0 or eff_h <= 0:
            self.flag = {"ok": False, "error": "Effective region has non-positive size."}
            raise RuntimeError("[Start/Target] Effective region has non-positive size.")

        # Clamp minimal_distance into feasible range
        if minimal_distance <= 2 * margin:
            print(
                f"[Start/Target] Warning: minimal_distance={minimal_distance:.2f} is very small "
                f"compared to margin={margin:.2f}."
            )
            print(f"Reset minimal_distance to {2 * margin:.2f}.")
            minimal_distance = 2 * margin
        elif minimal_distance > np.sqrt(eff_w**2 + eff_h**2):
            print(f"[Start/Target] Warning: minimal_distance={minimal_distance:.2f} is too large for the effective region.")
            minimal_distance = max(eff_w, eff_h)
            print(f"Reset minimal_distance to {minimal_distance:.2f}.")

        # Center of the map
        cx, cy = map_w * 0.5, map_h * 0.5

        # RNG
        rng = getattr(self, "rng", None)
        if rng is None:
            rng = np.random.default_rng(random_seed)
        unif = rng.uniform

        def sample_uniform_angle(valid_ranges, rng=np.random):
            """Sample a uniform angle over a set of disjoint [start, end) ranges."""
            lengths = [end - start for start, end in valid_ranges]
            total = sum(lengths)
            if total <= 0:
                raise RuntimeError("No valid angle range available.")
            u = rng.random() * total
            acc = 0.0
            for idx, ((start, end), length) in enumerate(zip(valid_ranges, lengths)):
                if u < acc + length:
                    angle = start + (u - acc)
                    return angle, idx
                acc += length
            return valid_ranges[-1][1] - 1e-12, len(valid_ranges) - 1

        def find_target_position(sx, sy, theta, d_target):
            """Find a target position opposite to start direction with a small random angular deviation."""
            delta_angle_range = np.deg2rad(30.0)
            tx = ty = None
            for _ in range(100):
                delta_angle = unif(-delta_angle_range, delta_angle_range)
                opposite_theta = (theta + np.pi + delta_angle) % (2 * np.pi)
                temp_tx = cx + d_target * np.cos(opposite_theta)
                temp_ty = cy + d_target * np.sin(opposite_theta)
                if x0 <= temp_tx <= x1 and y0 <= temp_ty <= y1:
                    dist = np.hypot(temp_tx - sx, temp_ty - sy)
                    if dist >= minimal_distance:
                        tx, ty = float(temp_tx), float(temp_ty)
                        break
                    else:
                        # Shrink search range if too close
                        delta_angle_range *= 0.9
            # Fallback if no valid target found
            if tx is None or ty is None:
                opposite_theta = (theta + np.pi) % (2 * np.pi)
                tx = cx + (minimal_distance / 2.0) * np.cos(opposite_theta)
                ty = cy + (minimal_distance / 2.0) * np.sin(opposite_theta)
            return tx, ty

        epsilon = 1e-6

        # Three geometric branches based on minimal_distance relative to eff_w and eff_h
        if minimal_distance > max(eff_w, eff_h):
            angle_range = np.arccos((eff_w / 2) / (minimal_distance / 2))
            angle_range2 = np.arcsin((eff_h / 2) / np.sqrt((eff_h / 2) ** 2 + (eff_w / 2) ** 2))
            angle_range3 = np.arcsin((eff_h / 2) / (minimal_distance / 2))
            valid_ranges = [
                (angle_range, angle_range2 - epsilon),
                (angle_range2, angle_range3 - epsilon),
                (np.pi - angle_range3, np.pi - angle_range2 - epsilon),
                (np.pi - angle_range2, np.pi - angle_range - epsilon),
                (np.pi + angle_range, np.pi + angle_range2 - epsilon),
                (np.pi + angle_range2, np.pi + angle_range3 - epsilon),
                (2 * np.pi - angle_range3, 2 * np.pi - angle_range2 - epsilon),
                (2 * np.pi - angle_range2, 2 * np.pi - angle_range - epsilon),
            ]
            theta, range_idx = sample_uniform_angle(valid_ranges, rng)
            if range_idx in [0, 3, 4, 7]:
                d_min = minimal_distance / 2
                d_max = abs((eff_w / 2) / np.cos(theta))
            elif range_idx in [1, 2, 5, 6]:
                d_min = minimal_distance / 2
                d_max = abs((eff_h / 2) / np.sin(theta))
            else:
                d_min = minimal_distance / 2
                d_max = minimal_distance / 2
            d_start = unif(d_min, d_max)
            sx = cx + d_start * np.cos(theta)
            sy = cy + d_start * np.sin(theta)
            self.start_position = (sx, sy)
            tx, ty = find_target_position(sx, sy, theta, d_start)
            self.target_position = (tx, ty)

        elif minimal_distance > min(eff_w, eff_h):
            if eff_w < eff_h:
                angle_range = np.arccos((eff_w / 2) / (minimal_distance / 2))
                angle_range2 = np.arcsin((eff_h / 2) / np.sqrt((eff_h / 2) ** 2 + (eff_w / 2) ** 2))
                valid_ranges = [
                    (angle_range, angle_range2 - epsilon),
                    (angle_range2, np.pi - angle_range2 - epsilon),
                    (np.pi - angle_range2, np.pi - angle_range - epsilon),
                    (np.pi + angle_range, np.pi + angle_range2 - epsilon),
                    (np.pi + angle_range2, 2 * np.pi - angle_range2 - epsilon),
                    (2 * np.pi - angle_range2, 2 * np.pi - angle_range - epsilon),
                ]
                theta, range_idx = sample_uniform_angle(valid_ranges, rng)
                if range_idx in [0, 2, 3, 5]:
                    d_min = minimal_distance / 2
                    d_max = abs((eff_w / 2) / np.cos(theta))
                elif range_idx in [1, 4]:
                    d_min = minimal_distance / 2
                    d_max = abs((eff_h / 2) / np.sin(theta))
                else:
                    d_min = minimal_distance / 2
                    d_max = minimal_distance / 2
                d_start = unif(d_min, d_max)
                sx = cx + d_start * np.cos(theta)
                sy = cy + d_start * np.sin(theta)
                self.start_position = (sx, sy)
                tx, ty = find_target_position(sx, sy, theta, d_start)
                self.target_position = (tx, ty)
            else:
                angle_range = np.arcsin((eff_h / 2) / np.sqrt((eff_h / 2) ** 2 + (eff_w / 2) ** 2))
                angle_range2 = np.arcsin((eff_h / 2) / (minimal_distance / 2))
                valid_ranges = [
                    (-angle_range, angle_range - epsilon),
                    (angle_range, angle_range2 - epsilon),
                    (np.pi - angle_range2, np.pi - angle_range - epsilon),
                    (np.pi - angle_range, np.pi + angle_range - epsilon),
                    (np.pi + angle_range, np.pi + angle_range2 - epsilon),
                    (2 * np.pi - angle_range2, 2 * np.pi - angle_range - epsilon),
                ]
                theta, range_idx = sample_uniform_angle(valid_ranges, rng)
                if range_idx in [0, 3]:
                    d_min = minimal_distance / 2
                    d_max = abs((eff_w / 2) / np.cos(theta))
                elif range_idx in [1, 2, 4, 5]:
                    d_min = minimal_distance / 2
                    d_max = abs((eff_h / 2) / np.sin(theta))
                else:
                    d_min = minimal_distance / 2
                    d_max = minimal_distance / 2
                d_start = unif(d_min, d_max)
                sx = cx + d_start * np.cos(theta)
                sy = cy + d_start * np.sin(theta)
                self.start_position = (sx, sy)
                tx, ty = find_target_position(sx, sy, theta, d_start)
                self.target_position = (tx, ty)
        else:
            angle_range = np.arcsin((eff_h / 2) / np.sqrt((eff_h / 2) ** 2 + (eff_w / 2) ** 2))
            valid_ranges = [
                (-angle_range, angle_range - epsilon),
                (angle_range, np.pi - angle_range - epsilon),
                (np.pi - angle_range, np.pi + angle_range - epsilon),
                (np.pi + angle_range, 2 * np.pi - angle_range - epsilon),
            ]
            theta, range_idx = sample_uniform_angle(valid_ranges, rng)
            if range_idx in [0, 2]:
                d_min = minimal_distance / 2
                d_max = abs((eff_w / 2) / np.cos(theta))
            elif range_idx in [1, 3]:
                d_min = minimal_distance / 2
                d_max = abs((eff_h / 2) / np.sin(theta))
            else:
                d_min = minimal_distance / 2
                d_max = minimal_distance / 2
            d_start = unif(d_min, d_max)
            sx = cx + d_start * np.cos(theta)
            sy = cy + d_start * np.sin(theta)
            self.start_position = (sx, sy)
            tx, ty = find_target_position(sx, sy, theta, d_start)
            self.target_position = (tx, ty)

        self.flag = {"ok": True, "error": None}
        return self.start_position, self.target_position, self.flag

    def _generate_obstacles(self, num_obstacles:int, random_seed=42):
        """Generate non-overlapping circular obstacles.

        Constraints:
            - Radius sampled from self.obstacle_radius_range (uniform).
            - Obstacles fully inside map (no touching boundary): distance from center to each boundary >= radius.
            - No overlap with start position (clearance >= start_clearance).
            - No overlap with target position (clearance >= target_clearance).
            - No overlap with previously placed obstacles (center distance >= sum of radii + clearance_between).

        Args:
            num_obstacles (int): desired number of obstacles.
            random_seed (int): seed for reproducibility (local generator).

        Returns:
            list[Obstacle]: list of generated Obstacle instances.
        """
        # Use unified RNG if available; else create a temporary one (does not affect self.rng)
        if self.rng is None:
            _rng = np.random.default_rng(random_seed)
        else:
            _rng = self.rng

        prob_min, prob_max = getattr(self, "current_obstacle_prob_range", (1.0, 1.0))
        try:
            prob_min = float(prob_min)
            prob_max = float(prob_max)
        except (TypeError, ValueError):
            prob_min, prob_max = 1.0, 1.0
        prob_min = max(0.0, min(1.0, prob_min))
        prob_max = max(prob_min, min(1.0, prob_max))

        map_w, map_h = self.map_size
        # Radius range (fallback defaults if not set)
        r_min, r_max = getattr(self, 'obstacle_radius_range', (5.0, 30.0))
        r_min = max(0.1, float(r_min))
        r_max = max(r_min, float(r_max))

        # Safety clearances
        agv_size = getattr(self.AGV_number1, 'agv_length', 0.0)
        start_clearance = max(2.0, agv_size * 5.0)
        target_clearance = max(2.0, agv_size * 5.0)
        clearance_between = max(1.0, agv_size * 5.0)  # gap between obstacles

        # Ensure start & target exist
        if not hasattr(self, 'start_position') or not hasattr(self, 'target_position'):
            raise AttributeError("start_position / target_position must be set before generating obstacles")
        sx, sy = self.start_position
        tx, ty = self.target_position

        generated = []
        attempts = 0
        max_attempts = num_obstacles * 200  # generous upper bound

        while len(generated) < num_obstacles and attempts < max_attempts:
            attempts += 1
            r = _rng.uniform(r_min, r_max)

            # Sample center so that obstacle stays fully inside map (avoid touching boundary)
            x = _rng.uniform(r, map_w - r)
            y = _rng.uniform(r, map_h - r)

            # Distance to start
            ds = np.hypot(x - sx, y - sy)
            if ds < r + start_clearance:
                continue
            # Distance to target
            dt = np.hypot(x - tx, y - ty)
            if dt < r + target_clearance:
                continue

            # Check overlap with existing obstacles
            overlap = False
            for obs in generated:
                d = np.hypot(x - obs.x, y - obs.y)
                if d < (r + obs.r + clearance_between):
                    overlap = True
                    break
            if overlap:
                continue

            if prob_min == prob_max:
                p = float(prob_min)
            else:
                p = float(_rng.uniform(prob_min, prob_max))
            generated.append(Obstacle(x, y, r, p))

        if len(generated) < num_obstacles:
            print(f"[Obstacles] Warning: requested {num_obstacles}, placed {len(generated)} after {attempts} attempts.")

        self.obstacles = generated
        return generated

    def _sample_success_probability(self, rng: np.random.Generator | None = None) -> float:
        """Sample the planning success probability for the current episode."""
        if rng is None:
            rng = self.rng if self.rng is not None else np.random.default_rng()

        p_min, p_max = self.p_success_range
        p_min = max(0.0, min(1.0, float(p_min)))
        p_max = max(p_min, min(1.0, float(p_max)))

        if p_min == p_max:
            sampled = p_min
        else:
            sampled = float(rng.uniform(p_min, p_max))

        self.p_success = float(np.clip(sampled, 0.0, 1.0))
        return self.p_success
    
    def _sample_obstacle_maps(self, *, obstacles: list[Obstacle] | None = None, rng: np.random.Generator | None = None, n_maps: int | None = None) -> list[list[Obstacle]]:
        """Sample obstacle realizations across multiple maps using per-obstacle probability.

        Args:
            obstacles (list[Obstacle] | None): Base obstacle templates defining position, radius, and appearance probability.
                Defaults to the current ``self.obstacles`` list.
            rng (np.random.Generator | None): Random number generator to use. Defaults to ``self.rng`` or a new generator.
            n_maps (int | None): Number of map realizations to sample. Defaults to ``self.N_maps``.

        Returns:
            list[list[Obstacle]]: A list with ``n_maps`` elements, each containing the obstacles that appear in that realization.
        """
        base_obstacles = obstacles if obstacles is not None else getattr(self, "obstacles", [])
        if n_maps is None:
            n_maps = getattr(self, "N_maps", 1)
        if rng is None:
            rng = self.rng if self.rng is not None else np.random.default_rng()

        sampled_maps: list[list[Obstacle]] = []
        spawn_mask = np.zeros((n_maps, len(base_obstacles)), dtype=bool)

        for map_idx in range(n_maps):
            realized_obstacles: list[Obstacle] = []
            for obs_idx, obs in enumerate(base_obstacles):
                prob = float(getattr(obs, "p", 1.0))
                if prob <= 0.0:
                    continue
                if prob >= 1.0 or rng.random() < prob:
                    realized_obstacles.append(Obstacle(obs.x, obs.y, obs.r, prob))
                    spawn_mask[map_idx, obs_idx] = True
            sampled_maps.append(realized_obstacles)

        self.obstacle_maps = sampled_maps
        self.obstacle_spawn_mask = spawn_mask
        return sampled_maps


    # -------------------------------------------------------------
    # Action decoding helpers
    # -------------------------------------------------------------
    def _decode_discrete_action(self, action_idx):
        """Map discrete action to (accel_command, yaw_rate_command).

        Args:
            action_idx: Either a scalar int (0-8) or array-like shape (2,) -> [i_accel, i_yaw]
        Returns:
            tuple(float,float): (accel_increment, yaw_rate_increment)
        """
        # Handle both single integer action (from RL agent) and MultiDiscrete action
        if np.isscalar(action_idx) or (hasattr(action_idx, 'shape') and action_idx.shape == ()):
            # Convert single integer to 2D indices (row-major order)
            action_int = int(action_idx)
            n_yaw_actions = len(self._yaw_rate_action_values)
            i_accel = action_int // n_yaw_actions
            i_yaw = action_int % n_yaw_actions
        else:
            # MultiDiscrete format: [i_accel, i_yaw]
            i_accel, i_yaw = int(action_idx[0]), int(action_idx[1])
            
        # Safety checks
        if not (0 <= i_accel < self._accel_action_values.shape[0]):
            raise IndexError(f"Acceleration action index {i_accel} out of range")
        if not (0 <= i_yaw < self._yaw_rate_action_values.shape[0]):
            raise IndexError(f"yaw action index {i_yaw} out of range")
        return self._accel_action_values[i_accel], self._yaw_rate_action_values[i_yaw]

    def step(self, action):
        """Gymnasium style step.

        Returns:
            obs (np.ndarray): flattened observation
            reward (float)
            terminated (bool): episode ended due to success/failure (goal, collision, out-of-bounds)
            truncated (bool): episode ended due to time/step limit
            info (dict)
        """
        # --- Action integration (incremental) ---
        # actionnumpyVecEnv
        action = np.asarray(action).flatten()
        
        if self.continuous_action:
            accel_command, yaw_rate_command = action
        else:
            # Decode discrete indices to actual increment values
            accel_command, yaw_rate_command = self._decode_discrete_action(action)
        target_speed = self.Previous_Command[0] + accel_command * self.control_dt
        target_heading = self.Previous_Command[1] + yaw_rate_command * self.control_dt
        # Clamp to AGV limits
        target_speed = np.clip(target_speed, 0.0, self.AGV_number1.max_speed)
        target_heading = np.clip(target_heading, self.AGV_number1.min_heading, self.AGV_number1.max_heading)

        simulation_steps = int(self.control_dt / self.AGV_number1.dynamic_simulation_dt)
        previously = self.AGV_number1.get_AGV_state().copy()
        new_agv_state = self.AGV_number1.update_AGV_state([target_speed, target_heading], simulation_steps)

        # Update the cumulative_path_distance
        path_dx= new_agv_state[0] - previously[0]
        path_dy= new_agv_state[1] - previously[1]
        path_step_distance = np.sqrt(path_dx**2 + path_dy**2)
        self.cumulative_path_distance += path_step_distance

        # --- Reward calculation ---
        #  TIMING NOTE: Obstacle penalty is calculated BEFORE collision detection
        # This means max_rate inside penalty calculation is "pre-collision" (action executed but collision not yet recorded)
        # This is correct: we want to judge "is this collision affordable" based on state BEFORE the collision
        reward = 0.0
        reward += self._calc_approach_reward(self.Previous_AGV_state, new_agv_state)
        reward += self._calc_time_penalty()
        reward += self._calc_heading_change_penalty(yaw_rate_command, self.Previous_action[1])
        
        # Calculate obstacle distance penalty (also updates multi_map_lidar_cache and lidar_avg)
        # Internal max_rate is "pre-collision" - collision detection hasn't updated map_states yet
        obstacle_penalty, success_rate_gap, avg_beam_penalties = self._calc_obstacle_distance_penalty_multi_maps(new_agv_state, self.obstacle_maps)
        reward += obstacle_penalty

        # --- Termination checks ---
        terminated = False
        truncated = False
        info = {"state": "in progress"}

        if self._check_map_boundaries(new_agv_state):
            reward += self._calc_out_of_bounds_penalty()
            terminated = True
            info["state"] = "out of bounds"
            info["expected_success_rate"] = 0.0
            info["target_success_rate"] = float(self.p_success)
            # update all in progress maps to out_of_bounds
            self._mark_multi_maps_out_of_bounds()
        elif self._check_multi_map_collision(new_agv_state):
            collision_penalty,max_achievable_rate_after,collision_terminal_flag = self._calc_multi_map_collision_penalty(new_agv_state) 
            reward += collision_penalty # partial collision penalty with beam-wise gap consideration
            info["collision_penalty"] = float(collision_penalty)  # Store for visualization (always available)
            if collision_terminal_flag :
                terminated = True
                info["state"] = "collision"
                info["expected_success_rate"] = max_achievable_rate_after
                info["target_success_rate"] = float(self.p_success)

        elif self._check_goal_reached(new_agv_state):
            # calculate the success probability
            multi_map_goal_reached_reward, real_success_prob = self._calc_multi_map_goal_reached_reward(new_agv_state)
            reward += multi_map_goal_reached_reward
            short_path_reward = self._calc_short_path_reward(new_agv_state,real_success_prob)
            reward += short_path_reward
            terminated = True
            info["actual_success_rate"] = float(real_success_prob)
            info["target_success_rate"] = float(self.p_success)
            info["goal_reward"] = float(multi_map_goal_reached_reward)  # Store for visualization
            
            # Classify based on actual vs target success rate
            if real_success_prob >= self.p_success:
                info["state"] = "goal reached"
            else:
                info["state"] = "path success rate below target"
        elif self._check_reach_max_steps(self.current_episode_step):
            truncated = True
            info["state"] = "max steps reached"
            # Calculate final maximum achievable success rate at max steps
            max_achievable_rate = self._calc_maximum_achievable_success_rate()
            info["expected_success_rate"] = max_achievable_rate
            info["target_success_rate"] = float(self.p_success)
            # update all in progress maps to reached max steps
            self._mark_multi_map_max_steps_exceeded()
        # --- Bookkeeping ---
        self.current_episode_step += 1
        self.total_steps += 1
        
        # Update history buffer with current (t) data for next step
        current_command = np.array([target_speed, target_heading], dtype=float)
        current_action = np.array([accel_command, yaw_rate_command], dtype=float)
        
        # Update dynamics history (only this is used in current observation)
        self._update_history_buffer(new_agv_state, current_action, current_command)
        
        self.Previous_action = np.array([accel_command, yaw_rate_command], dtype=float)
        self.Previous_Command = self.AGV_number1.get_current_commands().copy()
        self.Previous_AGV_state = self.AGV_number1.get_AGV_state().copy()

        return self._get_observation(), reward, terminated, truncated, info

    # -------------------------------------------------------------
    # Reset,support random settings and according to a config file
    # -------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None, *, 
              config_params: dict = None, scenario: dict | None = None, eval_mode: bool = False):
        """Reset the environment for a new episode.

        This method supports three distinct operational modes:
        
        **Mode 1: Training Mode** (default)
            - Purpose: Train the RL model with curriculum learning
            - Behavior: Randomly generates scenarios with progressive difficulty
            - Usage: `env.reset()` or `env.reset(eval_mode=False)`
            - Features:
                * Applies learning schedule adjustments
                * Updates curriculum difficulty based on total_steps
                * Supports runtime config overrides via config_params
        
        **Mode 2: Evaluation with Fixed Scenario**
            - Purpose: Periodic evaluation during training on fixed test scenarios
            - Behavior: Uses predefined scenarios for consistent performance tracking
            - Usage: `env.reset(scenario=test_scenario, eval_mode=True)`
            - Features:
                * Deterministic scenario from dictionary
                * No random generation
                * Ensures reproducible evaluation
        
        **Mode 3: Generalization Test**
            - Purpose: Test model generalization on unseen random scenarios after training
            - Behavior: Randomly generates scenarios WITHOUT curriculum updates
            - Usage: `env.reset(eval_mode=True)` (no scenario provided)
            - Features:
                * Random scenario generation
                * No schedule updates (frozen difficulty)
                * Tests model robustness

        Args:
            seed (int | None): Random seed for reproducibility (Gymnasium standard).
            options (dict | None): Additional options (Gymnasium standard). Can contain:
                - 'scenario': dict to override scenario parameter
                - 'eval_mode': bool to override eval_mode parameter
            config_params (dict, optional): Runtime config overrides for training mode only.
                Supported keys: 'obstacle_nums', 'min_start_target_distance',
                'obstacle_probability', 'success_probability_range', 'success_probability'
            scenario (dict | None): Scenario dictionary for deterministic evaluation.
                If provided, triggers Mode 2 (Evaluation with Scenario).
            eval_mode (bool): If True, switches to evaluation behavior (Mode 2 or 3).
                - With scenario: Mode 2 (fixed scenario)
                - Without scenario: Mode 3 (random generalization test)

        Returns:
            tuple: (observation, info)
                - observation (np.ndarray): Initial observation vector
                - info (dict): Episode information including:
                    * start_position, target_position
                    * obstacle_count, obstacle_probability_range
                    * success_probability, success_probability_range
                    * eval_mode, scenario_loaded
                    * scenario_id (if applicable)
                    * multi_map_states

        Examples:
            >>> # Training
            >>> obs, info = env.reset()
            
            >>> # Evaluation during training
            >>> obs, info = env.reset(scenario=test_scenarios[0], eval_mode=True)
            
            >>> # Post-training generalization test
            >>> obs, info = env.reset(eval_mode=True)
        """
        # ============================================================
        # 1. COMMON INITIALIZATION
        # ============================================================
        # Handle seeding
        if seed is not None:
            self.seed(seed)
        
        # Extract parameters from options dict (Gymnasium compatibility)
        if options is not None:
            if scenario is None and 'scenario' in options:
                scenario = options['scenario']
            if not eval_mode and 'eval_mode' in options:
                eval_mode = options['eval_mode']
        
        # Reset episode state
        self.current_episode_step = 0
        self.cumulative_path_distance = 0.0  # Reset path distance for new episode
        self._restore_base_reward_params()
        self._reset_history_buffer()
        self.map_states = ["in progress" for _ in range(self.N_maps)]
        self.multi_map_lidar_cache = [None for _ in range(self.N_maps)]
        
        # Ensure RNG is initialized
        if self.rng is None:
            self.seed()
        
        # ============================================================
        # 2. MODE DETERMINATION & SCENARIO GENERATION
        # ============================================================
        
        if eval_mode:
            # ====================================================
            # EVALUATION MODE (Mode 2 or Mode 3)
            # ====================================================
            
            if scenario is not None:
                # ------------------------------------------------
                # MODE 2: Evaluation with Fixed Scenario
                # ------------------------------------------------
                # Apply provided scenario for deterministic evaluation
                self.apply_scenario(scenario, strict=True)
                use_predefined_scenario = True
                
            elif self._scenario_loaded:
                # ------------------------------------------------
                # MODE 2: Reuse Previously Loaded Scenario
                # ------------------------------------------------
                # Scenario already loaded via apply_scenario()
                use_predefined_scenario = True
                
            else:
                # ------------------------------------------------
                # MODE 3: Generalization Test
                # ------------------------------------------------
                # Random scenario generation WITHOUT curriculum updates
                self._generate_random_scenario()
                use_predefined_scenario = False
        
        else:
            # ====================================================
            # TRAINING MODE (Mode 1)
            # ====================================================
            self.train_schedule_num += 1
            
            # Apply curriculum learning schedule
            self._apply_learning_schedule()
            
            # Apply runtime config overrides (if provided)
            if config_params:
                self._apply_config_overrides(config_params)
            
            # Generate random scenario with curriculum learning
            self._generate_random_scenario()
            use_predefined_scenario = False
        
        # ============================================================
        # 4. INITIALIZE AGV STATE
        # ============================================================
        self._initialize_agv_state(from_scenario=use_predefined_scenario)
        
        # ============================================================
        # 5. PREPARE OBSERVATION & INFO
        # ============================================================
        info = self._build_info_dict(eval_mode, use_predefined_scenario)
        
        # Initialize history buffer with current state
        current_agv_state = self.AGV_number1.get_AGV_state()
        zero_action = np.array([0.0, 0.0], dtype=float)
        zero_command = np.array([current_agv_state[3], current_agv_state[2]], dtype=float)
        
        # Initialize dynamics history (only this is used in current observation)
        self._update_history_buffer(current_agv_state, zero_action, zero_command)
        
        # ============================================================
        # 6. INITIALIZE LIDAR CACHE FOR MULTI-MAP OBSERVATIONS
        # ============================================================
        # Populate multi_map_lidar_cache with initial LiDAR readings for all maps
        # This ensures self.lidar_avg is ready before calling _get_observation()
        self._update_multi_map_lidar_cache()
        
        # Add multi-map states to info
        # info["multi_map_states"] = list(self.map_states)
        
        return self._get_observation(), info
    
    # ============================================================
    # HELPER METHODS FOR RESET
    # ============================================================
    
    def _apply_learning_schedule(self):
        """Apply curriculum learning schedule adjustments based on total_steps."""
        if self.learning_schedule is None:
            return
        
        steps = self.learning_schedule.get('steps', [])
        diffs = np.array(steps) - self.total_steps
        idx = max(0, len(diffs[diffs <= 0]) - 1)
        
        # Update obstacle count
        obstacle_nums_seq = self.learning_schedule.get('obstacle_nums', [])
        if obstacle_nums_seq:
            idx_on_obstacles = min(idx, len(obstacle_nums_seq) - 1)
            self.obstacle_nums = obstacle_nums_seq[idx_on_obstacles]
        
        # Update minimum start-target distance
        min_dist_seq = self.learning_schedule.get('min_start_target_distance', [])
        if min_dist_seq:
            idx_on_distance = min(idx, len(min_dist_seq) - 1)
            self.min_start_target_distance = min_dist_seq[idx_on_distance]
        
        # Update obstacle probability range
        prob_schedule = self.learning_schedule.get('obstacle_probability', [])
        if prob_schedule:
            idx_on_prob = min(idx, len(prob_schedule) - 1)
            prob_pair = prob_schedule[idx_on_prob]
            if isinstance(prob_pair, (list, tuple)) and len(prob_pair) == 2:
                try:
                    self.current_obstacle_prob_range = (float(prob_pair[0]), float(prob_pair[1]))
                except (TypeError, ValueError):
                    self.current_obstacle_prob_range = (1.0, 1.0)
            else:
                self.current_obstacle_prob_range = (1.0, 1.0)
        else:
            self.current_obstacle_prob_range = (1.0, 1.0)
        
        # Update success probability range
        success_schedule = self.learning_schedule.get('success_probability', [])
        if success_schedule:
            idx_on_success = min(idx, len(success_schedule) - 1)
            success_pair = success_schedule[idx_on_success]
            if isinstance(success_pair, (list, tuple)) and len(success_pair) == 2:
                try:
                    lo, hi = float(success_pair[0]), float(success_pair[1])
                    lo = max(0.0, min(1.0, lo))
                    hi = max(lo, min(1.0, hi))
                    self.p_success_range = (lo, hi)
                except (TypeError, ValueError):
                    pass
    
    def _apply_config_overrides(self, config_params: dict):
        """Apply runtime configuration parameter overrides."""
        if 'obstacle_nums' in config_params:
            self.obstacle_nums = int(config_params['obstacle_nums'])
        
        if 'min_start_target_distance' in config_params:
            self.min_start_target_distance = float(config_params['min_start_target_distance'])
        
        if 'obstacle_probability' in config_params:
            prob_pair = config_params['obstacle_probability']
            if isinstance(prob_pair, (list, tuple)) and len(prob_pair) == 2:
                try:
                    self.current_obstacle_prob_range = (float(prob_pair[0]), float(prob_pair[1]))
                except (TypeError, ValueError):
                    self.current_obstacle_prob_range = (1.0, 1.0)
        
        if 'success_probability_range' in config_params:
            sp = config_params['success_probability_range']
            if isinstance(sp, (list, tuple)) and len(sp) == 2:
                try:
                    lo, hi = float(sp[0]), float(sp[1])
                    lo = max(0.0, min(1.0, lo))
                    hi = max(lo, min(1.0, hi))
                    self.p_success_range = (lo, hi)
                except (TypeError, ValueError):
                    pass
        
        if 'success_probability' in config_params:
            try:
                val = float(config_params['success_probability'])
                self.p_success_range = (val, val)
            except (TypeError, ValueError):
                pass
    
    def _generate_random_scenario(self):
        """Generate random scenario (start/target/obstacles/maps)."""
        # Generate start and target positions
        self._generate_start_and_target_positions(
            self.min_start_target_distance, 
            random_flag=True, 
            random_seed=self.total_steps
        )
        
        # Generate obstacles
        self._generate_obstacles(
            self.obstacle_nums, 
            random_seed=self.total_steps + 100
        )
        
        # Sample success probability
        self._sample_success_probability()
        
        # Sample obstacle maps
        self._sample_obstacle_maps(n_maps=self.N_maps)
    
    def _initialize_agv_state(self, from_scenario: bool = False):
        """Initialize AGV state and related tracking variables.
        
        Args:
            from_scenario: If True, state already set by apply_scenario; 
                          If False, generate new initial state.
        """
        if from_scenario:
            # State already set in apply_scenario, just copy to tracking vars
            self.Previous_AGV_state = self.AGV_number1.get_AGV_state().copy()
        else:
            # Generate new initial state
            initial_heading = self.rng.uniform(-np.pi, np.pi)
            init_state = np.array([
                self.start_position[0],
                self.start_position[1],
                initial_heading,
                0.0,  # initial u velocity
                0.0,  # initial v velocity
                0.0   # initial r angular velocity
            ], dtype=float)
            
            self.AGV_number1.reset_AGV_state(init_state)
            self.Previous_AGV_state = init_state.copy()
        
        # Reset action and command tracking (common for all modes)
        self.Previous_action = np.array([0.0, 0.0], dtype=float)
        self.Previous_Command = np.array([
            self.Previous_AGV_state[3],  # speed
            self.Previous_AGV_state[2]   # heading
        ], dtype=float)
    
    def _build_info_dict(self, eval_mode: bool, scenario_loaded: bool) -> dict:
        """Build the info dictionary returned by reset.
        
        Args:
            eval_mode: Whether in evaluation mode
            scenario_loaded: Whether using a predefined scenario
            
        Returns:
            dict: Information about the episode
        """
        info = {
            'start_position': self.start_position,
            'target_position': self.target_position,
            'obstacle_count': len(self.obstacles),
            'obstacle_probability_range': tuple(self.current_obstacle_prob_range),
            'success_probability': float(self.p_success),
            'success_probability_range': tuple(self.p_success_range),
            'eval_mode': bool(eval_mode),
            'scenario_loaded': bool(scenario_loaded)
        }
        
        # Add scenario ID if available
        if self._loaded_scenario and 'scenario_id' in self._loaded_scenario:
            info['scenario_id'] = self._loaded_scenario['scenario_id']
        
        return info

    # -------------------------------------------------------------
    # Seeding & RNG management
    # -------------------------------------------------------------
    def seed(self, seed: int | None = None):
        """Set random seed for reproducibility.

        Args:
            seed (int | None): If None, generate a fresh seed.
        Returns:
            list[int]: single-element list containing the used seed (Gym convention)
        """
        if seed is None:
            ss = np.random.SeedSequence()
            seed = int(ss.entropy) % (2**32 - 1)
        else:
            seed = int(seed) % (2**32 - 1)

        self._seed_value = seed
        self._np_random, seed_out = seeding.np_random(self._seed_value)
        self.rng = np.random.default_rng(self._seed_value)
        return [int(seed_out)]

    # -------------------------------------------------------------
    # Additional methods for training compatibility
    # -------------------------------------------------------------
    def get_state_space_dimension(self):
        """Return the dimension of the observation space."""
        return self.observation_space.shape[0]
    
    def get_action_space_dimension(self):
        """Return the dimension of the action space."""
        if self.continuous_action:
            return self.action_space.shape[0]
        else:
            # For discrete action space, return the number of possible actions
            # This is the cartesian product of the two discrete dimensions
            return int(np.prod(self.action_space.nvec))
    
    def reset_with_eval_config(self, config):
        """Reset environment with a specific evaluation configuration."""
        obs, info = self.reset(scenario=config, eval_mode=True)
        return obs
    
    def episode_data(self):
        """Return current episode configuration data for saving/loading."""
        return {
            "start_position": [float(self.start_position[0]), float(self.start_position[1])],
            "target_position": [float(self.target_position[0]), float(self.target_position[1])], 
            "initial_heading": float(getattr(self, 'initial_heading', 0.0)),
            "p_success": float(self.p_success),
            "obstacles": [{"x": float(obs.x), "y": float(obs.y), "r": float(obs.r), "p": float(getattr(obs, 'p', 1.0))} 
                         for obs in self.obstacles]
        }

    @property
    def discount(self):
        """Discount factor for reward calculation."""
        return 0.99  # Default discount factor
    
    def get_reward_parameters(self) -> Dict[str, float]:
        """Get current reward function parameters for saving/reproducibility.
        
        Returns:
            Dict containing all reward-related parameters
        """
        return {
            'lambda_1': self.lambda_1,
            'lambda_2': self.lambda_2, 
            'lambda_3': self.lambda_3,
            'lambda_4': self.lambda_4,
            'lambda_5': self.lambda_5,
            'out_of_bounds_penalty': self.out_of_bounds_penalty,
            'collision_penalty': self.collision_penalty,
            'goal_reward': self.goal_reward,
            'max_episode_steps': self.max_episode_steps,
            'control_dt': self.control_dt,
            "detection_distance": self.AGV_number1.sensor.detection_distance,
            "map_size": self.map_size,
            "N_maps": self.N_maps,
            "hazard_zone_multiplier": self.hazard_zone_multiplier,
            "history_length": self.history_length,
            "p_success_delta": self.p_success_delta,
            'AGV_parameters': {
                'max_speed': self.AGV_number1.max_speed,
                'min_heading': self.AGV_number1.min_heading,
                'max_heading': self.AGV_number1.max_heading,
                'speed_acceleration_min': self.AGV_number1.speed_acceleration_min,
                'speed_acceleration_max': self.AGV_number1.speed_acceleration_max,
                'yaw_rate_min': self.AGV_number1.yaw_rate_min,
                'yaw_rate_max': self.AGV_number1.yaw_rate_max,
                'dynamic_simulation_dt': self.AGV_number1.dynamic_simulation_dt,
                'agv_length': self.AGV_number1.agv_length,
                'agv_width': self.AGV_number1.agv_width,
                'heading_damping_ratio': self.AGV_number1.dynamics.heading_damping_ratio,
                'speed_damping_ratio': self.AGV_number1.dynamics.speed_time_constant,
                'heading_natural_frequency': self.AGV_number1.dynamics.heading_natural_freq,
            }
            
        }
