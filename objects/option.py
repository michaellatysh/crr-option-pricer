# A class representing a financial option, which can be
# 1. either a call or a put option,
# 2. either European, American, or Bermudan style.
# It stores the option's parameters and provides methods to compute its payoff and other properties.

from dataclasses import dataclass
from datetime import date

import numpy as np


@dataclass
class Option:
    strike: float                     # K
    expiry: date                      # T
    exercise_style: str = "European"  # "European", "American" or "Bermudan"
    exercise_dates: tuple = ()        # Bermudan exercise dates


class CallOption(Option):
    def intrinsic_value(self, spot):
        return np.maximum(spot - self.strike, 0)  # (S - K)^+


class PutOption(Option):
    def intrinsic_value(self, spot):
        return np.maximum(self.strike - spot, 0)  # (K - S)^+
