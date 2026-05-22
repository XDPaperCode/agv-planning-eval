"""AGV dynamics heading model."""
import numpy as np

def _normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class AGV_Dynamics:
    """Autonomous Ground Vehicle dynamics model with heading control."""
    def __init__(self, agv_initial_state:np.ndarray):
        self.x = agv_initial_state[0]
        self.y = agv_initial_state[1]
        self.psi = agv_initial_state[2]
        self.u = agv_initial_state[3]
        self.v = agv_initial_state[4]
        self.r = agv_initial_state[5]
        self.heading_damping_ratio = 0.65  # damping ratio for heading dynamics
        self.heading_natural_freq = 0.25  # natural frequency for heading dynamics

        self.max_speed = 2.0  # maximum forward speed (m/s)
        self.min_speed = 0.0  # minimum forward speed (m/s)
        self.speed_time_constant = 1.0  # time constant for speed response (s)
    
    def set_dynamics_parameters(self,params:dict):
        if params is None:
            self.heading_damping_ratio = 0.65
            self.heading_natural_freq = 0.25
            self.speed_time_constant = 1.0
        else:
            self.heading_damping_ratio = params.get("heading_damping_ratio", 0.65)
            self.heading_natural_freq = params.get("heading_natural_freq", 0.25)
            self.speed_time_constant = params.get("speed_time_constant", 1.0)

    def get_current_state(self)->np.ndarray:
        return np.array([self.x, self.y, self.psi, self.u, self.v, self.r], dtype=np.float32)


    def set_state(self, state:np.ndarray):
        self.x = state[0]  # x coordinate of the AGV m
        self.y = state[1]  # y coordinate of the AGV m
        self.psi = state[2]  # heading angle of the AGV rad
        self.u = state[3]  # longitudinal velocity of the AGV m/s
        self.v = state[4]  # lateral velocity of the AGV m/s
        self.r = state[5]  # yaw rate of the AGV rad/s

    def step_agv_state(self,action:np.ndarray,dt:float,Step_nums:int = 1)->np.ndarray:

        target_speed = float(action[0])  # [0, max_speed]
        target_heading = float(action[1])  # [-pi, pi]

        zeta = self.heading_damping_ratio
        omega_n = self.heading_natural_freq
        
        for _step in range(Step_nums):
            error = _normalize_angle(self.psi - target_heading)
            x,y,psi=self.x,self.y,self.psi
            u,v,r=self.u,self.v,self.r

            r_dot = -2 * zeta * omega_n * r - (omega_n ** 2) * error
            r = r + r_dot * dt
            psi = _normalize_angle(psi + r * dt)

            # Position update in ENU frame (psi=0 East, CCW positive)
            new_x = x + (u * np.cos(psi) - v * np.sin(psi)) * dt
            new_y = y + (u * np.sin(psi) + v * np.cos(psi)) * dt

            # Speed response (first-order system): tau * du/dt + u = target_speed
            target_speed_clipped = np.clip(target_speed, self.min_speed, self.max_speed)
            speed_error = target_speed_clipped - u
            new_u = u + (speed_error / self.speed_time_constant) * dt

            self.x = new_x # x coordinate of the AGV m
            self.y = new_y # y coordinate of the AGV m
            self.psi = psi # heading angle of the AGV rad
            self.u = new_u  # longitudinal velocity of the AGV m/s
            self.v = 0.0  # lateral velocity of the AGV m/s
            self.r = r  # yaw rate of the AGV rad/s

        return np.array([self.x, self.y, self.psi, self.u, self.v, self.r], dtype=np.float32)
