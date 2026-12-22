## What the studies report on a shared benchmark

Many papers on the hypothesis measure alignment in the same way, so their numbers can be placed side by side. The shared setting uses the 1,024 image and caption pairs released by Huh et al. (WIT-1024), frozen models, the class token for vision, the mean token state for language, and mutual *k*-NN with *k* = 10, which is the overlap between the ten nearest neighbors in the two spaces, at the best pair of layers.

<details>
<summary><b>Nine studies that report results in this setting</b></summary>
<br>

| Study | What varies | Reported result |
|:--|:--|:--|
| [Huh et al. (2024)]({huh2024platonic}), App. C.2 | Language and vision models of different performance | Overlap rises with language performance and reaches about 0.16 |
| [Gröger et al. (2026)]({groger2026revisitingplatonic}), Table 2 | Calibration against shuffled pairs | The correlation with performance rank stays at 0.84 for overlap and falls from 0.86 to 0.45 for CKA |
| [Koepke et al. (2026)]({koepke2026backinto}), Figs. 2 and 7 | Gallery size, newer models | Overlap falls from 0.135 with 1,024 inputs to 0.008 with 15 million |
| [You et al. (2026)]({you2026convergesplatonic}), Fig. 2 | Neighbors or spanning trees | The two calibrated scores have a rank correlation of 0.97 |
| [Shi et al. (2026)]({shi2026platoaristotle}), Table F.2 | Choice of layers within a family | After calibration, the size trend of CKA falls from 0.89 to −0.02 for BLOOMZ |
| [Balestriero and LeCun (2026b)]({balestriero2026provingimproving}), Table 16 | Objective of the language encoder | A 109M text encoder reaches 0.184 with DINOv2-B and 0.197 with DINOv2-g |
| [Mashiah et al. (2026)]({mashiah2026unimodalaugmentation}), Fig. 26 | Objective of the language model | Encoders trained with augmentations align more with vision at smaller sizes |
| [Herbst et al. (2026)]({herbst2026wheredoes}), Figs. 1 and 3 | Captions, layers, benchmarks | The best layers reach 0.143 across modalities and 0.538 between two vision models |
| [Balestriero and LeCun (2026a)]({balestriero2026platonicreasoning}), Table 16 | 22 language models | Overlap ranges from 0.074 to 0.169 |

</details>

The panels below redraw results from these and two related papers. The alignment values come from the cited papers.

<table>
<tr>
<td width="33%"><img src="assets/figures/calibration_measure.png" alt="Published correlation of alignment with language performance, raw and calibrated, for four measures"></td>
<td width="33%"><img src="assets/figures/calibration_family.png" alt="Published correlation of CKA with model size, raw and calibrated, for four model families"></td>
<td width="33%"><img src="assets/figures/bench_candidates.png" alt="Published overlap against gallery size"></td>
</tr>
<tr>
<td valign="top"><b>The trend depends on the measure.</b> <a href="{groger2026revisitingplatonic}">Gröger et al. (2026)</a> calibrate scores against shuffled pairs. The correlation with language performance then weakens for CKA and persists for local neighborhoods.</td>
<td valign="top"><b>It also depends on the model family.</b> <a href="{shi2026platoaristotle}">Shi et al. (2026)</a> find that the size trend of CKA disappears after calibration in some families and persists in others.</td>
<td valign="top"><b>A larger gallery asks a harder question.</b> <a href="{koepke2026backinto}">Koepke et al. (2026)</a> find that overlap at ten neighbors (solid) falls as the gallery, the set of inputs searched for neighbors, grows, whereas overlap within the nearest 1% (dashed) stays stable. Values are read from their plot.</td>
</tr>
<tr>
<td width="33%"><img src="assets/figures/bench_size.png" alt="Published overlap against model size for dense and sparse models"></td>
<td width="33%" align="center"><img src="assets/figures/content_coco.png" alt="Published contribution of each word class to the overlap" width="80%"></td>
<td width="33%" align="center"><img src="assets/figures/use_transfer.png" alt="Published success of transferring a hidden state for three ways to choose layers" width="80%"></td>
</tr>
<tr>
<td valign="top"><b>Size needs a definition.</b> <a href="{balestriero2026platonicreasoning}">Balestriero and LeCun (2026a)</a> report overlap for 22 language models. Its relation to size is much clearer when sparse models are placed at their active size, which we take from the model cards.</td>
<td valign="top"><b>Object nouns contribute the most.</b> <a href="{kutlu2026convergingrepresentations}">Kutlu (2026b)</a> decomposes the overlap on COCO by word class. The skeleton keeps mainly function words.</td>
<td valign="top"><b>Aligned layers need not transfer.</b> <a href="{cheng2026platoskey}">Cheng et al. (2026b)</a> redirect factual recall with the hidden state of another model. The most aligned layers do much worse than the best ones.</td>
</tr>
</table>

## Supplementary checks

The survey relies on published results wherever they exist. We ran a few small checks in the shared setting to see whether published patterns recur with other models, using {n_language} frozen language models and {n_vision} frozen vision transformers. They complement the published findings and do not replace the original experiments.

<table>
<tr>
<td width="33%"><img src="assets/figures/metric_null.png" alt="Scores of trained, untrained, and shuffled pairs under three measures"></td>
<td width="33%"><img src="assets/figures/metric_trend.png" alt="Scores against model size before and after calibration"></td>
<td width="33%"><img src="assets/figures/bench_gallery.png" alt="Overlap against gallery size"></td>
</tr>
<tr>
<td valign="top"><b>References for raw scores.</b> In line with Gröger et al., shuffled pairs already reach a CKA of {cka_shuffled}, against {cka_trained} for true pairs. Untrained pairs reach an overlap of {mknn_untrained}, as <a href="{herbst2026wheredoes}">Herbst et al. (2026)</a> report for random weights.</td>
<td valign="top"><b>Trend with size.</b> In line with Gröger et al. and Shi et al., calibration lowers the rank correlation with size from {cka_raw} to {cka_cal} for CKA and leaves it at {mknn_cal} for overlap. Among the {n_big} models with at least 7B parameters, the trend for overlap is flat ({mknn_big}).</td>
<td valign="top"><b>Gallery size.</b> As Koepke et al. first reported, overlap at ten neighbors falls in a larger gallery (from {small} to {large} between 256 and 4,096 inputs), and overlap within the nearest 1% stays between {low} and {high}.</td>
</tr>
<tr>
<td width="33%"><img src="assets/figures/core.png" alt="Share of neighbor links common to all models in a set"></td>
<td width="33%" align="center"><img src="assets/figures/content_wit.png" alt="Share of the overlap kept after rewriting captions" width="80%"></td>
<td width="33%" align="center"><img src="assets/figures/use_retrieval.png" alt="Retrieval recall for three ways to choose layers" width="80%"></td>
</tr>
<tr>
<td valign="top"><b>From pairs to populations.</b> Published comparisons mostly report pairs. A vision model and a language model share {pair} of their neighbor links, whereas {size} models from different families share only {all}. Dashed lines show the average pair.</td>
<td valign="top"><b>Rewritten captions.</b> In line with Kutlu, nouns alone keep {nouns} of the overlap above chance, and captions without nouns keep {no_nouns}.</td>
<td valign="top"><b>A different use of layers.</b> When a linear map only has to retrieve the matching image, the most aligned layers reach a recall at 10 of {aligned}, close to {best} for the best layers in hindsight.</td>
</tr>
</table>

All scores are in [`results/`](results), and `scripts/summarize.py` computes the numbers in this section from them.
