
## Maps of the text

An embedding model turns each relevant sentence into a list of numbers. Sentences about similar things get similar numbers. These maps colour each area of the world by its kind of text. Areas with similar colours have similar text.

The relevant sentences in their original languages ($texts distinct texts, $hexagons H3 cells):

$landuse_block

The relevant sentences in English, original and translated ($pool_texts distinct texts, $pool_hexagons H3 cells):

$pool_block

<details>
<summary>How the maps are made</summary>

1. **Embed.** [`$model`]($model_url) embeds the $texts $selection. The English map uses the English ones among them, and the distinct English translations of the others. It leaves out the translations flagged `length_ratio_outlier` or `wrong_language`.
2. **Average.** Each H3 cell of about $cell_area km² takes the average of its sentences. A cell with fewer than $min_texts sentences stays grey.
3. **Find the main directions.** [PCA](https://en.wikipedia.org/wiki/Principal_component_analysis) finds the three directions in which the cells differ most. The variance of an axis is the share of the differences that it explains.
4. **Colour.** The scores on axes 1, 2 and 3 become red, green and blue.

</details>
