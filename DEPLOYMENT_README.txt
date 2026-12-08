SMART CROP HEALTH AND PRECISION FARMING PLATFORM
================================================

This folder contains the consolidated project package.

Included updates
----------------
1. Existing homepage structure and existing Flask pages are preserved.
2. Added static/images/farm-background.jpg and connected it to the homepage/dashboard styling.
3. Dashboard layout and styling have been polished, including small-screen layout rules.
4. Crop upload checks file extension, actual image format, image integrity and minimum dimensions.
5. A separate CLIP zero-shot image-content check is run before the crop-disease classifier. Low-confidence/non-leaf content is rejected instead of showing a disease prediction.
6. Render deployment configuration is included in render.yaml.

Run locally on Mac
------------------
1. Open this folder in VS Code.
2. In the VS Code terminal, create/activate a virtual environment if you already use one.
3. Install packages: pip install -r requirements.txt
4. Start: python app.py
5. Open the local address printed by Flask.

Deploy to Render
----------------
1. Push this project folder to a GitHub repository.
2. Sign in to Render and create a new Blueprint using that repository.
3. Render reads render.yaml and creates the web service and persistent disk.
4. Wait for the first build and model downloads to finish, then open the Render URL.
5. Test signup/login, dashboard, crop analysis, invalid non-leaf image, history and weather.

Important hosting notes
-----------------------
- A public permanent URL is created by Render only after deployment from the owner's Render account. This ZIP cannot contain a live URL before that account-side deployment is completed.
- The two AI models download during startup/build and require substantial RAM and disk. Choose a Render instance with enough memory for PyTorch + Transformers; a low-memory/free instance may fail to start or may sleep.
- The render.yaml uses a persistent disk for the SQLite database and uploaded images. Persistent disks are not available on every free hosting tier and may incur a hosting charge.
- The leaf/non-leaf check is an AI screening step, not a guarantee. Test with several crop-leaf photos and unrelated photos after deployment. Very unusual images may be misclassified; the app also uses a disease-model confidence threshold to avoid overconfident results.
- Keep the SECRET_KEY private. Do not publish credentials or API keys in GitHub.
