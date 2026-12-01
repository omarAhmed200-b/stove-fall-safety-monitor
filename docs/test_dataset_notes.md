# Synthetic test-data notes

The development workspace included synthetic storyboard crops representing 12 scenarios (T01–T11), plus annotated reference images and a manifest of intended outcomes. The full data is intentionally not published in this lightweight repository; one small source image is retained at `examples/stove_scene.jpg` for a smoke test.

All of the original images are AI-generated storyboard crops, not real camera/video frames. They are low resolution and most clean scenarios contain a single image. They cannot validate continuous tracking, fall events, metric distance, latency, child classification, or real-world safety performance. T07/T08 only illustrate postures in static images and T10 illustrates multiple persons without persistent tracking.

Do not use these synthetic assets to certify the system. Validate the installed camera and physical environment with an approved test plan before any real-world use.
