"""Unused PX4 setpoint stub. Not part of the 2D demo.

The semester scope is a 2D kinematic simulation. This file is not imported by
the simulator or the runner. It does not connect to a vehicle.
"""

from __future__ import annotations

FORWARD_SPEED_M_S = 2.0
YAW_RATE_RAD_S = 25.0 * 3.141592653589793 / 180.0


class MavsdkAdapter:
    """Map a command name to a body-frame velocity dictionary.

    ``connected`` stays False. There is no MAVSDK import and no socket.

    TODO: this stub is out of scope. Do not connect it to PX4 or Gazebo
    in the current project.
    """

    def __init__(self) -> None:
        self.connected = False

    def to_setpoint(self, command: str, duration_s: float, constant_forward: bool = False) -> dict:
        """Return a setpoint dictionary. Nothing is transmitted.

        Parameters
        ----------
        command : str
            ``yaw_left``, ``yaw_right``, ``forward``, or ``hover``.
        duration_s : float
            Hold time recorded in the dictionary. It is not sent anywhere.
        constant_forward : bool
            When True, a yaw command also carries forward speed.
        """
        forward = 0.0
        yaw_rate = 0.0
        if command == "forward":
            forward = FORWARD_SPEED_M_S
        elif command == "yaw_left":
            yaw_rate = YAW_RATE_RAD_S
            forward = FORWARD_SPEED_M_S if constant_forward else 0.0
        elif command == "yaw_right":
            yaw_rate = -YAW_RATE_RAD_S
            forward = FORWARD_SPEED_M_S if constant_forward else 0.0
        elif command == "hover":
            forward = 0.0
            yaw_rate = 0.0
        else:
            raise ValueError(command)
        return {
            "connected": self.connected,
            "frame": "body",
            "forward_m_s": forward,
            "right_m_s": 0.0,
            "down_m_s": 0.0,
            "yaw_rate_rad_s": yaw_rate,
            "duration_s": float(duration_s),
            "command": command,
        }
