"""The forms of the stem axis for trees scanned from the ground. No form is clearly the best one, so every search for
circles uses an axis of its own form, and the diameters are averaged."""

# node: distance between the nodes of the axis (m); rounds: largest number of rounds of the fit; stiffness: factor for
# the smoothness of the axis; larger: how much large rings count more in the lower stem (power of the radius); spread:
# width of the band around the circles of the scans (m); full: largest number of points per scan and slab that counts
USUAL = {"node": 0.25, "rounds": 24, "stiffness": 30.0, "larger": 0.25, "spread": 0.004, "full": 40.0}
AXIS_FORMS = [{**USUAL, **change} for change in (
    {}, {"spread": 0.008}, {"node": 0.15}, {"stiffness": 15.0}, {"full": 15.0}, {"larger": 0.5}, {"rounds": 60},
    {"node": 0.5})]
