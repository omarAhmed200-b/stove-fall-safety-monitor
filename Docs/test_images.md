# Test image notes

`Test_Images/Generated_Synthetic/` contains the 12 original input images from the documented synthetic storyboard dataset, organised by scenario `T01` through `T11`. They were copied from the development test dataset without altering the source workspace.

They are AI-generated storyboard crops, not real camera/video frames. Most scenarios have one image; T05 has two partial crops. They cannot validate continuous tracking, a fall transition, metric distance, latency, child classification, or real-world safety performance. Use them only as smoke tests for image loading, model inference, zone drawing, and result creation.

Annotated-reference images and alert/result screenshots are excluded because they are not original test inputs and could be mistaken for verified detector output. No real-person images with undocumented sharing authorization are included.
