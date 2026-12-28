"""Images, exposure times and laws of coronagraphic observations.

A sky (scenes by name), an :class:`Observatory` and an :class:`Exposure` go in.
:func:`expected` returns the mean record of the exposure, :func:`simulate` draws frames,
:func:`collect_background` and :func:`reduce_to_apertures` lead to an exposure time, and
:func:`law` is the probability of the frames of a visit. A :class:`Logbook` finds the
measured state of an instrument for the dates of a fit. The modules hold the rest.
"""

from coronagraphoto._learn_hyperparameters import Learned, learn_hyperparameters
from coronagraphoto.aperture_counts import (
    BACKGROUND,
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, Frame, check_exposures, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import (
    AbstractPart,
    EvenLight,
    Follows,
    Leftover,
    ModelErrors,
    PixelErrors,
    Share,
    Speckles,
)
from coronagraphoto.logbook import Logbook
from coronagraphoto.observation import (
    COMPONENTS,
    collect,
    detector_places,
    expected,
    source_response,
)
from coronagraphoto.observatory import Instrument, Observatory, Telescope, ZeroPoint
from coronagraphoto.visit import Shared, law, settled

__all__ = [
    "BACKGROUND",
    "COMPONENTS",
    "AbstractPart",
    "EvenLight",
    "Exposure",
    "Follows",
    "Frame",
    "Instrument",
    "Learned",
    "Leftover",
    "Logbook",
    "ModelErrors",
    "Observatory",
    "PixelErrors",
    "Share",
    "Shared",
    "Speckles",
    "Subtraction",
    "Telescope",
    "ZeroPoint",
    "check_exposures",
    "collect",
    "collect_background",
    "detector_places",
    "expected",
    "law",
    "learn_hyperparameters",
    "prepare",
    "reduce_to_apertures",
    "settled",
    "simulate",
    "source_response",
]
