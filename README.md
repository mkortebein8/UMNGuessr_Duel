## GeoDuel
##### Shaam Adam, Max Kortebein, Miles Sterner
 
This repository implements GeoDuel, a GeoGuessr-inspired game in which you attempt the location of various images on the University of Minnesota Minneapolis campus. The only catch is... you are facing off against a collection of geolocation AI models! We finetuned three CLIP variants with two different data splits each to create a variety of AI models which can guess the location of images on the U of M campus at a wide range of accuracies. Our worst model, using a zero-shot GeoCLIP backbone, almost never places guesses on the U of M campus while our model using a random image split and StreetCLIP backbone has a median guessing error of ~13 meters. Will you play it safe by choosing easy mode, step it up a notch in hard mode, or truly test your geolocation skills by choosing impossible mode?
 
Instructions:
1. Go to z.umn.edu/geoduel.
2. Choose a level of difficulty.
3. Play the game!
 
 
Important files:
- `train/embed_images.py`: Creates one embedding per image for each CLIP variant (GeoCLIP, StreetCLIP and vanilla CLIP) and saves them to `.npy` files.
- `train/train_eval.py`: Using the embeddings, splits the data, builds geocells, trains a PIGEON-style classification head per model, and evaluates it against several baselines. Writes everything to a folder in `runs/`.
- `runs/`: The outputs of `train_eval.py` for each experiment (see [Runs](#runs) below).
- `utils/`: Data collection (Mapillary, phone photos) and the script that builds the game's data from the runs.
- `docs/`: The game itself (static site served at z.umn.edu/geoduel).
