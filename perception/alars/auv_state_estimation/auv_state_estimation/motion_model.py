import numpy as np
from .geometry_utils import wrap

class SurfaceModel:
    def __init__(self, sigma_a, sigma_yaw):
        self.name = "surface"

        self.sigma_a = sigma_a
        self.sigma_yaw = sigma_yaw
        self.state_dim = 5

        self.eps = [1e-2] * 5 # for numerical jacobian

        self.i_x = 0
        self.i_y = 1
        self.i_yaw = 2
        self.i_vx = 3
        self.i_vy = 4

    def predict(self, X, dt):
        F = np.eye(5)
        F[0, 3] = dt
        F[1, 4] = dt

        px, py, yaw, vx, vy = X.reshape(-1)
        X_pred = np.array([
            [px + vx * dt],
            [py + vy * dt],
            [wrap(yaw)],
            [vx],
            [vy]
        ])
        return X_pred, F

    def build_Q(self, dt):
        Q = np.zeros((5, 5))
        q_cv = np.array([
            [dt**4 / 4.0, dt**3 / 2.0],
            [dt**3 / 2.0, dt**2]
        ])
        Q[np.ix_([0, 3], [0, 3])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([1, 4], [1, 4])] = q_cv * (self.sigma_a ** 2)
        Q[2, 2] = (dt * self.sigma_yaw) ** 2
        return Q
    
class DepthModel:
    # may work better than oscillator in very stochastic environments, but less stable in calm water.
    def __init__(self, sigma_a, sigma_z, sigma_yaw, k_z=0.4, d_z=0.1):
        self.name = "depth"

        self.sigma_a = sigma_a
        self.sigma_z = sigma_z
        self.sigma_yaw = sigma_yaw
        self.k_z = k_z
        self.d_z = d_z
        self.state_dim = 7

        self.eps = [1e-2] * 7 # for numerical jacobian
        self.eps[2] = 5e-2

        self.i_x = 0
        self.i_y = 1
        self.i_z = 2
        self.i_yaw = 3
        self.i_vx = 4
        self.i_vy = 5
        self.i_vz = 6

    def predict(self, X, dt):
        F = np.eye(7)
        F[0, 4], F[1, 5], F[2, 6] = dt, dt, dt
        px, py, z, yaw, vx, vy, vz = X.reshape(-1)

        F[6, 2] = -self.k_z * dt
        F[6, 6] = 1.0 - self.d_z * dt

        z_new = z + vz * dt
        vz_new = vz + (-self.k_z * z - self.d_z * vz) * dt

        X_pred = np.array([
            [px + vx * dt],
            [py + vy * dt],
            [z_new],
            [wrap(yaw)],
            [vx],
            [vy],
            [vz_new]
        ])
        return X_pred, F

    def build_Q(self, dt):
        Q = np.zeros((7, 7))
        q_cv = np.array([
            [dt**4 / 4.0, dt**3 / 2.0],
            [dt**3 / 2.0, dt**2]        
        ])
        Q[np.ix_([0, 4], [0, 4])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([1, 5], [1, 5])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([2, 6], [2, 6])] = q_cv * (self.sigma_z ** 2)
        Q[3, 3] = (dt * self.sigma_yaw) ** 2
        return Q
    
class PitchModel:
    # motion model that includes pitch dynamics
    # but since pitch is weakly observable, it doesn't work that well.
    # looking at target from an angle can help with observability, but only marginally.
    # obb ratio is a cue, but is noisy and only gives +- angle.
    def __init__(self, sigma_a, sigma_z, sigma_yaw, sigma_pitch, k_pitch=0.4, d_pitch=0.1):
        self.name = "pitch"
        self.sigma_a = sigma_a
        self.sigma_z = sigma_z
        self.sigma_yaw = sigma_yaw
        self.sigma_pitch = sigma_pitch
        self.k_pitch = k_pitch
        self.d_pitch = d_pitch
        self.state_dim = 9

        self.eps = [1e-2] * 9 # for numerical jacobian
        self.eps[2] = 5e-2
        self.eps[4] = 5e-2

        self.i_x = 0
        self.i_y = 1
        self.i_z = 2
        self.i_yaw = 3
        self.i_pitch = 4
        self.i_vx = 5
        self.i_vy = 6
        self.i_vz = 7
        self.i_pitch_rate = 8

    def predict(self, X, dt):
        F = np.eye(9)
        F[0, 5] = dt
        F[1, 6] = dt
        F[2, 7] = dt
        F[4, 8] = dt

        px, py, pz, yaw, pitch, vx, vy, vz, pitch_rate = X.reshape(-1)

        F[8, 4] = -self.k_pitch * dt
        F[8, 8] = 1.0 - self.d_pitch * dt

        pitch_new = pitch + pitch_rate * dt
        pitch_rate_new = pitch_rate + (-self.k_pitch * pitch - self.d_pitch * pitch_rate) * dt

        X_pred = np.array([[px + vx * dt],[py + vy * dt],[pz + vz * dt],[wrap(yaw)],[pitch_new],[vx],[vy],[vz],[pitch_rate_new]])
        return X_pred, F

    def build_Q(self, dt):
        Q = np.zeros((9, 9))
        q_cv = np.array([
            [dt**4 / 4.0, dt**3 / 2.0],
            [dt**3 / 2.0, dt**2]        
        ])
        Q[np.ix_([0, 5], [0, 5])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([1, 6], [1, 6])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([2, 7], [2, 7])] = q_cv * (self.sigma_z ** 2)

        Q[np.ix_([4, 8], [4, 8])] = q_cv * (self.sigma_pitch ** 2)

        Q[3, 3] = (dt * self.sigma_yaw) ** 2
        return Q

class OscillatorModel:
    # auv as oscillator
    def __init__(self, sigma_a, sigma_z, sigma_yaw,
                 omega=2.0, zeta=0.01):
        self.name = "oscillator"
        self.sigma_a = sigma_a
        self.sigma_z = sigma_z
        self.sigma_yaw = sigma_yaw

        self.eps = [1e-2] * 7 # for numerical jacobian
        self.eps[2] = 5e-2

        self.omega = omega 
        self.zeta = zeta 

        self.i_x = 0
        self.i_y = 1
        self.i_z = 2
        self.i_yaw = 3
        self.i_vx = 4
        self.i_vy = 5
        self.i_vz = 6
        self.state_dim = 7

    def predict(self, X, dt):

        px, py, z, yaw, vx, vy, vz = X.reshape(-1)

        px_new = px + vx * dt
        py_new = py + vy * dt

        z_new = z + vz * dt
        az = -2.0 * self.zeta * self.omega * vz - (self.omega ** 2) * z
        vz_new = vz + az * dt

        X_pred = np.array([
            [px_new],
            [py_new],
            [z_new],
            [wrap(yaw)],
            [vx],
            [vy],
            [vz_new],
        ])

        F = np.eye(7)
        F[self.i_x, self.i_vx] = dt
        F[self.i_y, self.i_vy] = dt
        F[self.i_z, self.i_vz] = dt
        F[self.i_vz, self.i_z] = -(self.omega ** 2) * dt
        F[self.i_vz, self.i_vz] = 1.0 - 2.0 * self.zeta * self.omega * dt

        return X_pred, F

    def build_Q(self, dt):
        Q = np.zeros((7, 7))
        q_cv = np.array([
            [dt**4 / 4.0, dt**3 / 2.0],
            [dt**3 / 2.0, dt**2]        
        ])
        Q[np.ix_([self.i_x, self.i_vx], [self.i_x, self.i_vx])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([self.i_y, self.i_vy], [self.i_y, self.i_vy])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([self.i_z, self.i_vz], [self.i_z, self.i_vz])] = q_cv * (self.sigma_z ** 2)
        Q[self.i_yaw, self.i_yaw] = (dt * self.sigma_yaw) ** 2
        return Q
    
class DoubleOscillatorModel:
    # AUV z motion as superposition of slow oscillation + faster oscillation
    def __init__(
        self,
        sigma_a=0.01,
        sigma_z_slow=1.0,
        sigma_z_fast=3.0,
        sigma_yaw=0.1,
        omega_slow=1.0,
        zeta_slow=0.01,
        omega_fast=2.0,
        zeta_fast=0.01,
    ):
        self.name = "double_oscillator"

        self.sigma_a = sigma_a
        self.sigma_z_slow = sigma_z_slow
        self.sigma_z_fast = sigma_z_fast
        self.sigma_yaw = sigma_yaw

        self.omega_slow = omega_slow
        self.zeta_slow = zeta_slow
        self.omega_fast = omega_fast
        self.zeta_fast = zeta_fast

        self.state_dim = 9

        self.i_x = 0
        self.i_y = 1
        self.i_z_slow = 2
        self.i_yaw = 3
        self.i_vx = 4
        self.i_vy = 5
        self.i_vz_slow = 6
        self.i_z_fast = 7
        self.i_vz_fast = 8

        self.eps = [1e-2] * self.state_dim
        self.eps[self.i_z_slow] = 5e-2
        self.eps[self.i_z_fast] = 5e-2

    def predict(self, X, dt):
        px, py, z_s, yaw, vx, vy, vz_s, z_f, vz_f = X.reshape(-1)

        px_new = px + vx * dt
        py_new = py + vy * dt

        # slow oscillator
        az_s = -2.0 * self.zeta_slow * self.omega_slow * vz_s - (self.omega_slow ** 2) * z_s
        z_s_new = z_s + vz_s * dt
        vz_s_new = vz_s + az_s * dt

        # Fast oscillator
        az_f = -2.0 * self.zeta_fast * self.omega_fast * vz_f - (self.omega_fast ** 2) * z_f
        z_f_new = z_f + vz_f * dt
        vz_f_new = vz_f + az_f * dt

        X_pred = np.array([
            [px_new],
            [py_new],
            [z_s_new],
            [wrap(yaw)],
            [vx],
            [vy],
            [vz_s_new],
            [z_f_new],
            [vz_f_new],
        ])

        F = np.eye(self.state_dim)

        F[self.i_x, self.i_vx] = dt
        F[self.i_y, self.i_vy] = dt

        F[self.i_z_slow, self.i_vz_slow] = dt
        F[self.i_vz_slow, self.i_z_slow] = -(self.omega_slow ** 2) * dt
        F[self.i_vz_slow, self.i_vz_slow] = 1.0 - 2.0 * self.zeta_slow * self.omega_slow * dt

        F[self.i_z_fast, self.i_vz_fast] = dt
        F[self.i_vz_fast, self.i_z_fast] = -(self.omega_fast ** 2) * dt
        F[self.i_vz_fast, self.i_vz_fast] = 1.0 - 2.0 * self.zeta_fast * self.omega_fast * dt

        return X_pred, F

    def build_Q(self, dt):
        Q = np.zeros((self.state_dim, self.state_dim))

        q_cv = np.array([
            [dt**4 / 4.0, dt**3 / 2.0],
            [dt**3 / 2.0, dt**2],
        ])

        Q[np.ix_([self.i_x, self.i_vx], [self.i_x, self.i_vx])] = q_cv * (self.sigma_a ** 2)
        Q[np.ix_([self.i_y, self.i_vy], [self.i_y, self.i_vy])] = q_cv * (self.sigma_a ** 2)

        Q[np.ix_([self.i_z_slow, self.i_vz_slow], [self.i_z_slow, self.i_vz_slow])] = q_cv * (self.sigma_z_slow ** 2)

        Q[np.ix_([self.i_z_fast, self.i_vz_fast], [self.i_z_fast, self.i_vz_fast])] = q_cv * (self.sigma_z_fast ** 2)

        Q[self.i_yaw, self.i_yaw] = (dt * self.sigma_yaw) ** 2

        return Q

class AdaptiveOmegaOscillatorModel:
    """
    Oscillator model with omega as an estimated state.

    State:
        X = [x, y, z, yaw, vx, vy, vz, omega]^T

    Dynamics:
        x_dot     = vx
        y_dot     = vy
        z_dot     = vz
        yaw_dot   = 0
        vx_dot    = 0
        vy_dot    = 0
        vz_dot    = -omega^2 * (z - z_ref) - 2*zeta*omega*vz
        omega_dot = w_omega

    Notes:
        - omega is treated as a slowly varying parameter / random walk.
        - This model is quite nonlinear because omega affects the z dynamics.
        - In practice, omega is weakly observable from monocular OBB measurements,
          so sigma_omega and initial covariance must be tuned carefully.
    """

    def __init__(
        self,
        sigma_a=0.01,
        sigma_z=1.0,
        sigma_yaw=np.deg2rad(3.0),
        sigma_omega=0.05,
        omega_initial=1.26,
        omega_min=0.2,
        omega_max=5.0,
        zeta=0.01,
        z_ref=0.0,
    ):
        self.name = "adaptive_omega_oscillator"

        self.state_dim = 8

        self.sigma_a = sigma_a
        self.sigma_z = sigma_z
        self.sigma_yaw = sigma_yaw
        self.sigma_omega = sigma_omega

        self.omega_initial = omega_initial
        self.omega_min = omega_min
        self.omega_max = omega_max

        self.zeta = zeta
        self.z_ref = z_ref

        # State indices
        self.i_x = 0
        self.i_y = 1
        self.i_z = 2
        self.i_yaw = 3
        self.i_vx = 4
        self.i_vy = 5
        self.i_vz = 6
        self.i_omega = 7

        # Numerical differentiation step sizes for measurement Jacobian:
        # [x, y, z, yaw, vx, vy, vz, omega]
        self.eps = np.array([
            1e-2,   # x
            1e-2,   # y
            5e-2,   # z
            1e-3,   # yaw
            1e-2,   # vx
            1e-2,   # vy
            1e-2,   # vz
            1e-3,   # omega
        ], dtype=float)

    def _safe_omega(self, omega):
        """
        Keep omega within a reasonable range.

        This prevents the EKF from trying negative or extremely large frequencies,
        which can make the oscillator unstable.
        """
        if not np.isfinite(omega):
            return float(self.omega_initial)

        return float(np.clip(omega, self.omega_min, self.omega_max))

    def predict(self, X, dt):
        X = np.asarray(X, dtype=float).reshape(self.state_dim, 1)

        x = X[self.i_x, 0]
        y = X[self.i_y, 0]
        z = X[self.i_z, 0]
        yaw = X[self.i_yaw, 0]
        vx = X[self.i_vx, 0]
        vy = X[self.i_vy, 0]
        vz = X[self.i_vz, 0]
        omega = self._safe_omega(X[self.i_omega, 0])

        z_rel = z - self.z_ref

        # Oscillator acceleration
        az = -(omega ** 2) * z_rel - 2.0 * self.zeta * omega * vz

        # State prediction
        X_pred = np.zeros((self.state_dim, 1))

        X_pred[self.i_x, 0] = x + vx * dt
        X_pred[self.i_y, 0] = y + vy * dt

        # Constant-acceleration integration over one EKF step
        X_pred[self.i_z, 0] = z + vz * dt
        X_pred[self.i_vz, 0] = vz + az * dt

        X_pred[self.i_yaw, 0] = wrap(yaw)
        X_pred[self.i_vx, 0] = vx
        X_pred[self.i_vy, 0] = vy

        # Omega random walk. The mean stays constant, noise is added in Q.
        X_pred[self.i_omega, 0] = omega

        # Clamp predicted omega as well.
        X_pred[self.i_omega, 0] = self._safe_omega(X_pred[self.i_omega, 0])

        # Analytic Jacobian F = df/dx
        F = np.eye(self.state_dim)

        F[self.i_x, self.i_vx] = dt
        F[self.i_y, self.i_vy] = dt

        da_dz = -(omega ** 2)
        da_dvz = -2.0 * self.zeta * omega
        da_domega = -2.0 * omega * z_rel - 2.0 * self.zeta * vz

        F[self.i_z, self.i_vz] = dt

        F[self.i_vz, self.i_z] = da_dz * dt
        F[self.i_vz, self.i_vz] = 1.0 + da_dvz * dt
        F[self.i_vz, self.i_omega] = da_domega * dt

        F[self.i_omega, self.i_omega] = 1.0

        return X_pred, F

    def build_Q(self, dt):
        """
        Process noise covariance.

        sigma_a:
            horizontal acceleration uncertainty

        sigma_z:
            vertical acceleration/disturbance uncertainty

        sigma_yaw:
            yaw random walk uncertainty

        sigma_omega:
            omega random walk uncertainty

        For x/vx, y/vy and z/vz, we use the same constant-acceleration
        discretization as the other motion models.
        """
        Q = np.zeros((self.state_dim, self.state_dim))

        q_cv_xy = np.array([
            [dt ** 4 / 4.0, dt ** 3 / 2.0],
            [dt ** 3 / 2.0, dt ** 2],
        ])

        q_cv_z = np.array([
            [dt ** 4 / 4.0, dt ** 3 / 2.0],
            [dt ** 3 / 2.0, dt ** 2],
        ])

        # x/vx process noise
        Q[np.ix_([self.i_x, self.i_vx], [self.i_x, self.i_vx])] = (
            q_cv_xy * self.sigma_a ** 2
        )

        # y/vy process noise
        Q[np.ix_([self.i_y, self.i_vy], [self.i_y, self.i_vy])] = (
            q_cv_xy * self.sigma_a ** 2
        )

        # z/vz process noise
        Q[np.ix_([self.i_z, self.i_vz], [self.i_z, self.i_vz])] = (
            q_cv_z * self.sigma_z ** 2
        )

        # yaw random walk
        Q[self.i_yaw, self.i_yaw] = (dt * self.sigma_yaw) ** 2

        # omega random walk.
        #
        # If sigma_omega is interpreted as continuous-time random-walk noise
        # [rad/s per sqrt(second)], then Q = sigma_omega^2 * dt.
        #
        # If you instead want to interpret sigma_omega as a per-step rate-like
        # noise, you can change this to (dt * sigma_omega)^2.
        Q[self.i_omega, self.i_omega] = self.sigma_omega ** 2 * dt

        return Q
    
    
class ConstantAccelerationZModel:
    """
    Constant-acceleration model for vertical motion.

    State:
        X = [x, y, z, yaw, vx, vy, vz, az]^T

    Meaning:
        x, y  : horizontal position
        z     : vertical position
        yaw   : yaw-axis angle
        vx,vy : horizontal velocity
        vz    : vertical velocity
        az    : vertical acceleration

    This model does not assume a fixed wave frequency.
    Instead, it uses the latest estimated vertical velocity/acceleration
    to predict short-term vertical motion.
    """

    def __init__(
        self,
        sigma_a=0.01,
        sigma_yaw=0.05,
        sigma_jerk_z=0.01,
        sigma_az_random_walk=0.05,
    ):
        self.state_dim = 8

        # Horizontal acceleration noise
        self.sigma_a = sigma_a

        # Yaw random-walk noise
        self.sigma_yaw = sigma_yaw

        # Vertical jerk noise.
        # Higher value => z acceleration can change faster.
        self.sigma_jerk_z = sigma_jerk_z

        # Extra simple random-walk noise on az.
        # Can be set low if sigma_jerk_z is enough.
        self.sigma_az_random_walk = sigma_az_random_walk

        # Numerical differentiation step sizes:
        # [x, y, z, yaw, vx, vy, vz, az]
        self.eps = np.array([
            1e-3,  # x
            1e-3,  # y
            1e-3,  # z
            1e-3,  # yaw
            1e-3,  # vx
            1e-3,  # vy
            1e-3,  # vz
            1e-3,  # az
        ], dtype=float)

    def predict(self, X, dt):
        X = np.asarray(X, dtype=float).reshape(self.state_dim, 1)

        x = X[0, 0]
        y = X[1, 0]
        z = X[2, 0]
        yaw = X[3, 0]
        vx = X[4, 0]
        vy = X[5, 0]
        vz = X[6, 0]
        az = X[7, 0]

        X_pred = X.copy()

        # Horizontal constant velocity
        X_pred[0, 0] = x + vx * dt
        X_pred[1, 0] = y + vy * dt

        # Vertical constant acceleration
        X_pred[2, 0] = z + vz * dt + 0.5 * az * dt * dt
        X_pred[6, 0] = vz + az * dt

        # Constant yaw
        X_pred[3, 0] = yaw

        # Constant velocities
        X_pred[4, 0] = vx
        X_pred[5, 0] = vy

        # Constant vertical acceleration
        X_pred[7, 0] = az

        # State transition Jacobian
        F = np.eye(self.state_dim)

        # x/y velocity coupling
        F[0, 4] = dt
        F[1, 5] = dt

        # z/vz/az coupling
        F[2, 6] = dt
        F[2, 7] = 0.5 * dt * dt
        F[6, 7] = dt

        return X_pred, F

    def build_Q(self, dt):
        Q = np.zeros((self.state_dim, self.state_dim))

        # ----------------------------
        # x/vx white acceleration noise
        # ----------------------------
        q_xy = self.sigma_a ** 2

        Q[0, 0] = 0.25 * dt**4 * q_xy
        Q[0, 4] = 0.5 * dt**3 * q_xy
        Q[4, 0] = 0.5 * dt**3 * q_xy
        Q[4, 4] = dt**2 * q_xy

        # ----------------------------
        # y/vy white acceleration noise
        # ----------------------------
        Q[1, 1] = 0.25 * dt**4 * q_xy
        Q[1, 5] = 0.5 * dt**3 * q_xy
        Q[5, 1] = 0.5 * dt**3 * q_xy
        Q[5, 5] = dt**2 * q_xy

        # ----------------------------
        # z/vz/az jerk noise
        # ----------------------------
        # If jerk j is white noise:
        # z  += (1/6) j dt^3
        # vz += (1/2) j dt^2
        # az += j dt
        q_j = self.sigma_jerk_z ** 2

        Q[2, 2] = (dt**6 / 36.0) * q_j
        Q[2, 6] = (dt**5 / 12.0) * q_j
        Q[2, 7] = (dt**4 / 6.0) * q_j

        Q[6, 2] = Q[2, 6]
        Q[6, 6] = (dt**4 / 4.0) * q_j
        Q[6, 7] = (dt**3 / 2.0) * q_j

        Q[7, 2] = Q[2, 7]
        Q[7, 6] = Q[6, 7]
        Q[7, 7] = dt**2 * q_j

        # Optional extra az random walk.
        Q[7, 7] += dt**2 * self.sigma_az_random_walk**2

        # ----------------------------
        # yaw random walk
        # ----------------------------
        Q[3, 3] = dt**2 * self.sigma_yaw**2

        return Q