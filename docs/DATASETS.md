# Preparing training data

> Back to [Documentation Index](./INDEX.md)

The Dataset Loader asks four things, in order, in its **Training data** panel: where the data is, what you train,
which folders play which part, and where the captions come from. Everything it sets is an ordinary setting of the
node, so "Show these as plain settings" shows the same values.

## What you train

| Task | Target folder | Extra folders | Models |
| :--- | :--- | :--- | :--- |
| T2I, text to image | pictures | none | FLUX.2 Klein, Qwen-Image 2.1, MOSS-Image, MiniMax-H3 Image |
| Edit / R2I, reference to image | pictures | one per reference picture: `<Picture 1>`, `<Picture 2>`… | FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3 Image |
| T2V, text to video | clips (pictures may be mixed in) | none | LTX-2.5 |
| FL2V, first and last frame to video | clips | none: the frames come from each clip | MiniMax-H3 Video FL2VA |
| R2V, references to video | clips | pictures, clips or sounds: `<Picture N>`, `<Video N>`, `<Audio N>` | MiniMax-H3 Video Ref2VA |
| V2V, video to video | clips | a folder whose name starts with `guide`, laid on the timeline | MiniMax-H3 Video Ref2VA |
| A2V, audio to video | clips | a folder of sounds: `<Audio 1>` | MiniMax-H3 Video Ref2VA |

First frame only (I2V) is not available yet: FL2VA training always gives the first and last frames.

A video training also takes pictures, each as a one-frame clip: a target folder with both is a **mixed** dataset,
and the panel says how many of each it found.

## Folders are paired by file name

```
datasets/HeadSwap/
├── target/  001.png 002.png …   the pictures the model learns to produce
├── body/    001.png 002.png …   <Picture 1>
└── face/    001.png 002.png …   <Picture 2>
```

Choose **Fill from a folder** and pick `HeadSwap`: `target` (or the first subfolder) becomes the target and the
others become references in name order; reorder or remove them with the arrows and ×. A reference folder can also
hold one subfolder per reference (`refs/ref_1`, `refs/ref_2`): it then counts as several references.

## Captions

- **From the .txt files**: `001.png` takes `001.txt`.
- **From the .txt files, and a default where a file has none.**
- **The same caption for every item**: the .txt files are ignored. Write the references the way the prompt names
  them, for example `replace the head of the person with the head from <Picture 2>`.

A trigger word is added in front of every caption when set.
