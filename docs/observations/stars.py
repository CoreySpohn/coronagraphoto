"""A star without planets, for the example observations."""

from skyscapes.scene import FlatStar, Scene


def lone_star(flux_phot_per_nm_m2, dist_pc, **where):
    """Return the scene of one star with the same photon flux at every wavelength."""
    orbit = dict.fromkeys(("a_AU", "e", "i_rad", "W_rad", "w_rad", "M0_rad"), ())
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2),
        planets=(),
        star_mass_Msun=1.0,
        planet_mass_Msun=(),
        dist_pc=dist_pc,
        dust_free=True,  # no exozodi and no local zodi: starlight is the subject
        **orbit,
        **where,
    )
