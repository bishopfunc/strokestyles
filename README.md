# Strokestyles
Font segmentation code (Python)

## strokestyles module file structure
### outline_analysis.py
Contains functions for interior/exterior medial axis generation/processing and CSF analysis.
Medial axes are stored as networkx graphs, with additional properties contained in the graphs dictionary.
As an example for a medial axis `MA` the corresponding disks are stored as `MA.graph['disks']`.

### feature_skeleton.py
Contains the `FeatureSkeleton` object, which abstracts most of the steps described in section 4 of the paper. That is extended medial axes, access to CSFs and corresponding features, and mappings between CSFs and medial axis forks. Note that in the code the "extended" medial axis is considered as a default, and is assigned to a variable simply named `MA`.

### stroke_decomposition.py
Contains the core of the segmetation procedure, which is done through the `StrokeDecomposition` object. It takes a `FeatureSkeleton` as an input identifies junctions and constructs stroke scaffolds. Stroke scaffolds are constructed and stored as a `BranchGrouper` object.

### junction_parsing.py
Contains a `JunctionParsing` objects that constructs useful stroke representations from a `StrokeDecomposition` object, and allows to export them for use in stylization applications.

### stroke_similarity.py
Contains utilities to compute stroke similarities for stroke areas.

