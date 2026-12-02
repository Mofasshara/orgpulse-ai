"""Optional external data sources. The default OrgPulse source is the deterministic in-process
generator; anything here is opt-in and must hand the engine the SAME stream shapes, leaving all
validation to the engine's shared chokepoints (never cleaning data on the way in)."""
