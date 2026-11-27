import random
import os
from PIL import Image

def generate_alper_words(include_a: bool = True) -> tuple[list[str], list[str]]:
    """
    Generates sharp and round pseudowords following the method
    from Alper and Averbuch-Elor.
    Args:
        include_a: Whether or not to include the neutral 'a' in generation.
    Returns a tuple  of (sharp, round) words.
    """
    sc = list('ptkshx') # sharp consonants
    sv = list('eia') if include_a else list('ei') # sharp vowels
    rc = list('bdgmnl') # round consonants
    rv = list('oua') if include_a else list('ou') # round vowels

    sharp_words = [f'{c1}{v1}{c2}{v2}{c1}{v1}' for c1 in sc for v1 in sv for c2 in sc for v2 in sv]
    round_words = [f'{c1}{v1}{c2}{v2}{c1}{v1}' for c1 in rc for v1 in rv for c2 in rc for v2 in rv]

    return sharp_words, round_words

def generate_nielsen_words() -> tuple[list[str], list[str]]:
    """
    Generates sharp and round pseudowords following Nielsen
    and Rendall with the method from Kouwenhoven.
    """
    consonants_sonorant = ['m', 'n', 'l']  # curved
    consonants_plosive = ['p', 't', 'k']  # jagged
    vowels_rounded = ['oo', 'oh', 'ah']  # curved
    vowels_nonrounded = ['ee', 'ay', 'uh']  # jagged

    round_syllables = [f'{c}{v}' for c in consonants_sonorant for v in vowels_rounded]
    sharp_syllables = [f'{c}{v}' for c in consonants_plosive for v in vowels_nonrounded]
    
    round_words = [f'{s1}{s2}' for s1 in round_syllables for s2 in round_syllables]
    sharp_words = [f'{s1}{s2}' for s1 in sharp_syllables for s2 in sharp_syllables]

    return sharp_words, round_words

def get_dataset(generator: str, image_dir: str = "Selected_images", random_seed: int = None) -> list[dict]: 
    """
    Generates a bouba-kiki dataset with image-text pairings. 
    generator decides which method is used for generating pseudowords. Either "alper" or "nielsen". 
    random_seed is used for random sampling of generated pseudowords.
    Images should be labeled with "curved" or "jagged" as part of their file name.
    """
    if random_seed is not None:
        random.seed(random_seed)

    if generator not in ["nielsen", "alper"]:
        raise NotImplementedError(f"Unknown generator: {generator}")

    image_paths = sorted(list(os.listdir(image_dir)))
    num_pseudolabels = len(image_paths) - 4 # How many generated pseudowords are needed
    if num_pseudolabels % 2 != 0:
        raise ValueError(f"Odd number of images in {image_dir}")

    if generator == "nielsen":
        sharp_words, round_words = generate_nielsen_words()
    else: # generator == "alper"
        sharp_words, round_words = generate_alper_words(include_a=True)

    round_words =  random.sample(round_words, num_pseudolabels // 2) + ["bouba", "maluma"] # curved/jagged always come in pairs, so division by 2 from each
    sharp_words =  random.sample(sharp_words, num_pseudolabels // 2) + ["kiki", "takete"]
    
    dataset = []
    
    for img_file in image_paths:
        image = Image.open(os.path.join(image_dir, img_file))
        if image.mode != "RGB":
            image = image.convert("RGB")

        if "curved" in img_file:
            label = round_words.pop()
        else:
            label = sharp_words.pop()

        text = f"The label for this image is {label}"

        dataset.append(
            {"image" : image,
             "text" : [text]} # List to work seamlessly with the platonic code, where sometiems multiple texts
        )

    return dataset

if __name__ == "__main__":
    get_dataset("nielsen", random_seed=42)