"""Experiment E0: does the corpus text add to AlphaEarth satellite embeddings?

The EUNIS level-1 habitats of OSM places in Europe are predicted from frozen features (AlphaEarth
vectors, the places' English sentences, or both) with a linear probe and a small MLP.

- ``places``: the places kept, their level-1 gold and their region splits (``aef-places``);
- ``aef``: one AlphaEarth 2021 vector per place, read from the published COGs (``aef-sample``);
- ``text``: one English text vector per place and relevance definition (``aef-text``);
- ``features``: the feature sets the probes read, fitted on the training places only;
- ``probe``: the linear and MLP probes, selected on validation, scored on test (``aef-probe``).
"""
