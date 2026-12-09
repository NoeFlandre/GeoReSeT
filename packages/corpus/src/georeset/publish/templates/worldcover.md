<!-- files -->

${files_cell}one row per polygon, with its WorldCover label and class shares (see [WorldCover labels](#worldcover-labels))
<!-- section -->

## WorldCover labels

`$path` gives each polygon the share of each [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) land-cover class (v200, 10 m pixels, worldwide, eleven classes) over the pixels whose centre lies inside it (`worldcover_code`, `worldcover_shares`, and the largest share, the lowest code on a tie, in `max_worldcover_share_code` and `max_worldcover_share_label`); join on `polygon_id`. It has the layout of the [EUNIS labels](#eunis-labels), and the values of the WorldCover ground truth of [GeoReSeT-Corpus-Assessment](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment), whose code made it ([`label-corpus-worldcover`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment)). If no pixel centre lies inside, the pixel under the polygon's centroid is used (`label_method` = `centroid`; otherwise `polygon`), with shares `[1.0]`. Polygons over about 400 km² are read from the map's overviews, at 4 million pixels at most. `unlabelled_reason` gives why a polygon has no label (`all_nodata` where the map has no pixel, as on the open sea): $labelled of the $polygons polygons have one.

<!-- license -->

* WorldCover labels (`$path`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium.
