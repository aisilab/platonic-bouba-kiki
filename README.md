# Platonic Representations of Bouba and Kiki
The aim of this project is to investigate the Bouba-Kiki effect in VLMs, specifically analyzing whether the effect is more pronounced in bigger models. This is done based on the findings and methodology of [The Platonic Representation Hypothesis](https://github.com/minyoungg/platonic-rep) 


<h3> Running alignment </h3>
<br />

<b> (1) Extracting features</b>

First, we extract features from the models. Specify pseudoword generation method using the --subset flag.

```bash
# extract all language model features and pool them along each block
python extract_features.py --dataset boubakiki --subset nielsen --modelset val --modality language --pool avg

# Extract last layer features of all vision models
python extract_features.py --dataset boubakiki --subset nielsen --modelset val --modality vision --pool cls
```

The resulting features are stored in `./results/features` 

<b> (2) Measuring vision-language alignment</b>

After extracting the features, you can compute the alignment score by 

```bash
python measure_alignment.py --dataset boubakiki --subset nielsen --modelset val \
        --modality_x language --pool_x avg --modality_y vision --pool_y cls --metric top_sim
```

The resulting alignment scores will be stored in `./results/alignment`

```python
>>> fp = './results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/top_sim.npy'
>>> result = np.load(fp, allow_pickle=True).item()
>>> print(results.keys()
dict_keys(['scores', 'indices'])
>>> print(result['scores'].shape) # 12 language models x 17 vision models
(12, 17)
```
