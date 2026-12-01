import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

def get_alignment_score(result, x_idx, y_idx, layer_selection="max", x_layer=-1, y_layer=-1):
    """
    Extract an alignment score from a model-pair layer alignment matrix.

    Args:
        result: Loaded alignment result dictionary.
        x_idx: Language model index.
        y_idx: Vision model index.
        layer_selection:
            "max"      - Maximum across all layer combinations.
            "last"     - Final language and vision layers.
            "specific" - Explicitly selected layers.
        x_layer: Language layer index.
        y_layer: Vision layer index.

    Returns:
        Scalar alignment score.
    """
    scores = result["scores"][(x_idx, y_idx)]

    if layer_selection == "max":
        return scores.max()

    elif layer_selection == "last":
        return scores[-1, -1]

    elif layer_selection == "two_thirds":
        x_idx_layer = round((scores.shape[0] - 1) * 2 / 3)
        y_idx_layer = round((scores.shape[1] - 1) * 2 / 3)

        return scores[x_idx_layer, y_idx_layer]

    elif layer_selection == "specific":
        return scores[x_layer, y_layer]

    else:
        raise ValueError(
            f"Unknown layer_selection: {layer_selection}"
        )


def plot_metric_figure(result, filename, language_models, vision_families, layer_selection, x_layer, y_layer):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=False)
    lvm = 0
    for i, (v_family, variants) in enumerate(vision_families.items()):
        ax = axes[i]
        
        for variant in variants:
            scores = [get_alignment_score(
                result, x_idx, lvm, layer_selection=layer_selection,x_layer=x_layer, y_layer=y_layer)
                for x_idx in range(len(language_models))]
            
            ax.plot(language_models, scores, marker='o', markersize=4, label=variant)
            lvm = lvm + 1

        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize=8, loc='upper right')
        ax.tick_params(axis='x', rotation=90)
        ax.spines.right.set_visible(False)
        ax.spines.top.set_visible(False)
        ax.margins(0.05, 0.2)
        
        ax.set_ylabel(fr"Alignment to $\mathbf{{{v_family}}}$", fontsize=13)

    plt.tight_layout()
    plt.savefig(filename)
    print(f"Saved: {filename}")


def plot_arranged(result, filename, language_models, vision_families, big_family, layer_selection, x_layer, y_layer):
    fig = plt.figure(figsize=(20, 9), constrained_layout=True)

    fig.set_constrained_layout_pads(
        w_pad=0.01,
        h_pad=0.01,
        wspace=0.02,
        hspace=0.02
    )

    gs = gridspec.GridSpec(
        2, 3,
        figure=fig,
        width_ratios=[2.5, 1, 1],
        height_ratios=[1, 1]
    )

    # Big plot axis
    ax_big = fig.add_subplot(gs[:, 0])

    small_axes = [
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
    ]

    # To enable choosing the big figure, but not changing using the wrong result
    family_to_ax = {}
    small_iter = iter(small_axes)

    for v_family in vision_families.keys():
        if v_family == big_family:
            family_to_ax[v_family] = ax_big
        else:
            family_to_ax[v_family] = next(small_iter)

    lvm = 0
    for v_family, variants in vision_families.items():
        ax = family_to_ax[v_family]

        for variant in variants:
            scores = [get_alignment_score(
                result, x_idx, lvm, layer_selection=layer_selection,x_layer=x_layer, y_layer=y_layer)
                for x_idx in range(len(language_models))]
            if ax is ax_big:
                ax.plot(
                    language_models,
                    scores,
                    marker='o',
                    markersize=10,
                    lw=3,
                    label=variant
                )
            else:
                ax.plot(
                    language_models,
                    scores,
                    marker='o',
                    markersize=6,
                    lw=2,
                    label=variant
                )
            lvm = lvm + 1

        ax.grid(True, linestyle='--', alpha=0.5)
        ax.tick_params(axis='x', rotation=90)
        ax.spines.right.set_visible(False)
        ax.spines.top.set_visible(False)
        ax.margins(0.05, 0.2)
        if ax is ax_big:
            ax.set_ylabel(fr"Alignment to $\mathbf{{{v_family}}}$", fontsize=30)
            ax.legend(fontsize=18, loc='upper right')
            ax.tick_params(axis='both', labelsize=18)
        else:
            ax.set_ylabel(v_family, fontsize=20)
            ax.legend(fontsize=12, loc='upper right')
            ax.tick_params(axis='both', labelsize=12)


    plt.savefig(filename)
    print(f"Saved: {filename}")



results = ["results/alignment/boubakiki/alper/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k5.npy",
"results/alignment/boubakiki/alper/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k10.npy",
"results/alignment/boubakiki/alper/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k16.npy",
#"results/alignment/boubakiki/alper/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/top_sim_L2.npy",
"results/alignment/boubakiki/alper/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/top_sim_cosine.npy",
"results/alignment/boubakiki/alper/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/cka.npy",
"results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k5.npy",
"results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k10.npy",
"results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k16.npy",
#"results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/top_sim_L2.npy",
"results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/top_sim_cosine.npy",
"results/alignment/boubakiki/nielsen/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/cka.npy"]

# minhuh_k10 = "results/alignment/minhuh/prh/wit_1024/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/mutual_knn_k10.npy"
# minhuh_top_sim_L2 = "results/alignment/minhuh/prh/wit_1024/val/language_pool-avg_prompt-False_vision_pool-cls_prompt-False/top_sim_L2.npy"

language_models = [
    "bloomz0.56b", "bloomz1.1b", "bloomz1.7b", "bloomz3b", "bloomz7b",
    "openllama3b", "openllama7b", "openllama13b", 
    "llama7b", "llama13b", "llama33b", "llama65b"
]

vision_families = {
    "ImageNet21K": ["tiny", "small", "base", "large"],
    "MAE": ["base", "large", "huge"],
    "DINOv2": ["small", "base", "large", "giant"],
    "CLIP": ["base", "large", "huge"],
    "CLIP (I12K ft)": ["base", "large", "huge"]
}

sns.set_theme(style="ticks", palette="colorblind")

layer_selection = "max"
x_layer = -1 # Language layer to use
y_layer = -1 # Vision layer to use

for path in results:
    output_name =  (path.split("/")[2] + "-" + 
                    path.split("/")[3] + "-" + 
                    path.split("/")[-1].split(".")[0] 
                    + f"-{layer_selection}.pdf")
    result = np.load(path, allow_pickle=True).item()
    plot_metric_figure(result, "figures/" + output_name, language_models, vision_families, layer_selection, x_layer, y_layer)
    if "top_sim" in output_name:
        output_name = "arranged-" + output_name
        plot_arranged(result, "figures/" + output_name, language_models, vision_families, 
                      big_family="CLIP", layer_selection=layer_selection, x_layer=x_layer, y_layer=y_layer)

