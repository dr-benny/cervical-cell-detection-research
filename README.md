# Optimized YOLOv8 + DenseNet Pipeline for Fast Cervical Cell Detection

Notebooks behind my paper *Optimized YOLOv8 + DenseNet Pipeline for Fast Cervical Cell Detection* (ICSEC 2025, IEEE Xplore). The work was done at Universitas YARSI, Indonesia, in June 2025.

The pipeline has two stages. **YOLOv8n** finds every cell in a Pap smear image, and **DenseNet121** classifies each cell as normal or abnormal. The goal was to make the pipeline fast on an ordinary CPU, step by step, measuring each change on the same 40 test images.

## Results

From [`ProformanceTest.ipynb`](ProformanceTest.ipynb), 40 test images, CPU only:

| Step | Change | Total time | Speed-up |
|---|---|---|---|
| Naive | YOLOv8 detector, one classifier call per cell | 60.03 s | 1.0× |
| 1 | Classify all cells of an image in **one batch** | 23.11 s | 2.6× |
| 2 | Batching + single-class YOLOv8n detector | 14.93 s | 4.0× |
| 3 | Both models in **ONNX Runtime** | 12.75 s | 4.7× |
| 4 | ONNX Runtime + **8 worker threads**, each with its own sessions | **6.97 s** | **8.6×** |

For comparison, YOLOv8 detection alone, with no classification, took 14.91 s. The final two-stage pipeline is about twice as fast as that.

**Main finding.** The bottleneck was the overhead of calling the classifier once per cell, not the model compute. Batching the crops removed most of it. ONNX Runtime and a pool of sessions spread across CPU threads did the rest.

## Notebooks

| Notebook | What it covers |
|---|---|
| [`ProformanceTest.ipynb`](ProformanceTest.ipynb) | The main run behind the table above |
| [`ProformanceTest-Copy1.ipynb`](ProformanceTest-Copy1.ipynb) | Extended run: finding which stage is slow, drawing cost, multi-class vs single-class detectors (6.34 s final time on this run) |
| [`TestWith100images.ipynb`](TestWith100images.ipynb) | The optimized pipeline on 100 test images: 16.17 s, against 38.64 s for YOLOv8 detection alone |

Outputs are kept exactly as they ran. Timings vary a little between runs on the same machine.

## Models and dataset

- **Detector:** YOLOv8n fine-tuned in PyTorch (Ultralytics) for a single "cell" class.
- **Classifier:** DenseNet121 in Keras/TensorFlow. Input is a 90×90 RGB crop; output is a sigmoid probability of abnormal.
- **ONNX exports** of both models are in [Platform-deploy-AI](https://github.com/dr-benny/Platform-deploy-AI). That repo also has the Go API that serves this pipeline with a concurrent session pool.
- **Dataset:** CRIC Pap smear images via [Roboflow](https://universe.roboflow.com/viume/my-first-project-qyizm), licensed CC BY 4.0. Model weights and dataset images are not in this repo.

## Acknowledgements

Thanks to the Universitas YARSI team for hosting the research.

## Citation

> T. Tachaanantakit, "Optimized YOLOv8 + DenseNet Pipeline for Fast Cervical Cell Detection," in *2025 International Conference on Software Engineering and Computer Science (ICSEC)*, Chiang Mai, Thailand, 2025. IEEE Xplore.
