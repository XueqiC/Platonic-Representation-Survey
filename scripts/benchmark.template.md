Many papers on the hypothesis measure agreement in the same way, so their numbers can be placed side by side. The shared setting uses the 1,024 image and caption pairs released by Huh et al. (WIT-1024), frozen models, the class token for vision, the mean token state for language, and the overlap between the ten nearest neighbors in the two spaces (mutual 10-NN) at the best pair of layers.

<details>
<summary><b>Nine studies that report results in this setting</b></summary>
<br>

| Study | What varies | Reported result |
|:--|:--|:--|
| [Huh et al. (2024)]({huh2024platonic}), App. C.2 | Language and vision models of different performance | Overlap rises with language performance and reaches about 0.16 |
| [Gröger et al. (2026)]({groger2026revisitingplatonic}), Table 2 | Calibration against shuffled pairs | The correlation with performance rank stays at 0.84 for overlap and falls from 0.86 to 0.45 for CKA |
| [Koepke et al. (2026)]({koepke2026backinto}), Figs. 2 and 7 | Number of candidates, newer models | Overlap falls from 0.135 with 1,024 candidates to 0.008 with 15 million |
| [You et al. (2026)]({you2026convergesplatonic}), Fig. 2 | Neighbors or spanning trees | The two calibrated scores have a rank correlation of 0.97 |
| [Shi et al. (2026)]({shi2026platoaristotle}), Table F.2 | Choice of layers within a family | After calibration, the size trend of CKA falls from 0.89 to −0.02 for BLOOMZ |
| [Balestriero and LeCun (2026b)]({balestriero2026provingimproving}), Table 16 | Objective of the language encoder | A 109M text encoder reaches 0.184 with DINOv2-B and 0.197 with DINOv2-g |
| [Mashiah et al. (2026)]({mashiah2026unimodalaugmentation}), Fig. 26 | Objective of the language model | Encoders trained with augmentations agree more with vision at smaller sizes |
| [Herbst et al. (2026)]({herbst2026wheredoes}), Figs. 1 and 3 | Captions, layers, benchmarks | The best layers reach 0.143 across modalities and 0.538 between two vision models |
| [Balestriero and LeCun (2026a)]({balestriero2026platonicreasoning}), Table 16 | 22 language models | Overlap ranges from 0.074 to 0.169 |

</details>

We filled the gaps between these studies with one comparison of **{n_language} language models** and **{n_vision} vision transformers**.

<table>
<tr>
<td width="33%"><img src="assets/figures/metric_null.png" alt="Scores of trained, untrained, and shuffled pairs under three measures"></td>
<td width="33%"><img src="assets/figures/core.png" alt="Share of neighbor links on which every model in a set agrees"></td>
<td width="33%"><img src="assets/figures/rewrites.png" alt="Overlap after rewriting captions"></td>
</tr>
<tr>
<td valign="top"><b>Raw CKA needs a reference.</b> Shuffled pairs already score {cka_shuffled} against {cka_trained} for true pairs. Overlap stays near zero for shuffled ({mknn_shuffled}) and untrained ({mknn_untrained}) pairs.</td>
<td valign="top"><b>Pairs agree more than populations.</b> A vision model and a language model share {pair} of their neighbor links, whereas {size} models from different families share only {all}. Dashed lines show the average pair.</td>
<td valign="top"><b>Nouns carry much of the agreement.</b> Of the overlap above chance, nouns alone keep {nouns}, shuffled words keep {shuffled}, and captions without nouns keep {no_nouns}.</td>
</tr>
<tr>
<td width="33%"><img src="assets/figures/metric_trend.png" alt="Scores against model size before and after calibration"></td>
<td width="33%"><img src="assets/figures/bench_gallery.png" alt="Overlap against the number of candidates"></td>
<td width="33%" align="center"><img src="assets/figures/use_retrieval.png" alt="Retrieval recall for three ways to choose layers" width="75%"></td>
</tr>
<tr>
<td valign="top"><b>The size trend depends on the measure.</b> Calibration lowers its rank correlation from {cka_raw} to {cka_cal} for CKA and leaves it at {mknn_cal} for overlap. Among the {n_big} models with at least 7B parameters, the trend for overlap is flat ({mknn_big}). Lines join the means of models of similar size.</td>
<td valign="top"><b>More candidates ask a harder question.</b> Overlap at ten neighbors falls from {small} to {large} between 256 and 4,096 items, and overlap within the nearest 1% stays between {low} and {high}.</td>
<td valign="top"><b>Aligned layers retrieve well.</b> Through a fitted linear map, the most aligned layers reach a recall at 10 of {aligned}, close to {best} for the best layers in hindsight.</td>
</tr>
</table>

All scores are in [`results/`](results), and `scripts/summarize.py` computes the numbers above from them.
