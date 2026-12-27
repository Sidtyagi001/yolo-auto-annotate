# Sample images

Five small public photos used by the test-suite, by the CLI examples and by the
notebook (which downloads the same five URLs into `auto_annotate_work/images`
on its first run when that folder is empty).

| File | Size | Source |
|---|---|---|
| `bus.jpg` | 810 × 1080 | Ultralytics assets, <https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg> |
| `zidane.jpg` | 1280 × 720 | Ultralytics assets, <https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/zidane.jpg> |
| `dog.jpg` | 768 × 576 | Darknet data, <https://github.com/pjreddie/darknet/blob/master/data/dog.jpg> |
| `horses.jpg` | 773 × 512 | Darknet data, <https://github.com/pjreddie/darknet/blob/master/data/horses.jpg> |
| `eagle.jpg` | 773 × 512 | Darknet data, <https://github.com/pjreddie/darknet/blob/master/data/eagle.jpg> |

They are the standard computer-vision demo images published in those public
repositories (Ultralytics: AGPL-3.0; Darknet: public domain / Unlicense).
They are included only as convenient inference inputs; no annotations from
those repositories are used. Replace them with your own images for real work —
the tool never uploads anything anywhere; inference runs locally (or in your
own Colab runtime).
