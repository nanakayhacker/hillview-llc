"""Source -> Pathway -> Trap gold tracing (sink-to-source).

A third module beside Alluvial and Hard Rock Gold Prospectivity Mapping, served by the same blueprint at
/source-pathway-trap. It reads the same layers (and can import a project of either module), takes point evidence
of gold enrichment (stream sediment, soil, placer pits, heavy-mineral concentrates, rock chips or any other
quantitative point data), and works upstream / upslope from where the gold was found (the sink or trap) to where it
most probably came from (the source):

  geomorph  grid, DEM, D8 flow, flow distance, SPI / STI / TWI, unit stream power, channel steepness (ksn), chi,
            knickpoints and slope breaks, valley-floor width, hard-rock plausibility prior
  samples   reading, detection-limit handling, snapping drainage samples to the channel, duplicates
  network   sample-delimited sub-catchments (drainage data) or upslope footprints (soil data): the forward model
  inverse   regularised, bounded least-squares unmixing (Hawkes 1976 generalised by Lipp et al. 2021 and
            Barnes & Lipp 2024), cross-validated model and smoothing choice, bootstrap uncertainty, resolution
            and point-spread recovery tests
  pathway   Hawkes productivity and its increments, forward-routed dispersion trains, source-to-trap flow paths,
            placer trap efficiency and placer potential
  followup  where to sample next to narrow each source zone (bisection of the posterior source mass)
  pipeline  stages, results, outputs and reports
"""
