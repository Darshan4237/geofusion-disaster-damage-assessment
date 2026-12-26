GeoFusion live spatial-analysis upload source

This package contains the exact 838 held-out image pairs from the Swin-Tiny Colab export, plus their matching coordinates and actual class labels.

Files:
- swin_tiny_adaptive_test_metadata.csv: upload this as the Metadata CSV in the app. It has image_id, latitude, longitude, and actual_class.
- batch_01 through batch_42: paired image folders. Each batch has up to 20 files under street/ and satellite/. Pair names match exactly.
- upload_manifest.csv: index showing which rows are in each batch.

Use in the app:
1. Open Predict and scroll to Batch predictions for spatial analysis.
2. For one batch folder, select all files in batch_NN/street for Street-level images, and all files in batch_NN/satellite for Satellite images.
3. Select swin_tiny_adaptive_test_metadata.csv as Metadata CSV.
4. Run the batch. Repeat for batch_02 through batch_42. Do not mix files between batches.
5. Open Live prediction analysis. The saved results accumulate across batches.

Batch Grad-CAM: each completed row has a “View Grad-CAM” control that opens street and satellite explanations for that prediction.

Live KDE requires at least 3 geolocated predictions including a severe prediction. Live Gi* requires 20 or more geolocated predictions with both severe and non-severe cases. Actual labels in the metadata populate the live confusion matrix and metrics. Live DBSCAN has been removed from the interface; the saved held-out DBSCAN result remains under experiment references.

The metadata image_id must match the image filename stem. Coordinates are latitude/longitude in decimal degrees. Do not use the training split for held-out evaluation.
