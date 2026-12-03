# Purrception

An interactive webcam prototype that trains a small expression classifier in the browser, then maps its predictions to local meme artwork.

## Run it

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. Camera access requires `localhost`/`127.0.0.1` or HTTPS. Allow camera access when prompted.

## Deploy to GitHub Pages

Push the `main` branch to GitHub. The workflow in [`.github/workflows/deploy.yml`](./.github/workflows/deploy.yml) builds and deploys the app automatically to `https://mleu8.github.io/meme/`.

In the repository settings, open **Pages** and set **Source** to **GitHub Actions**. The production build uses `/meme/` as its base path so scripts and local meme artwork load from the project-page URL.

## How it works

- Participants first review the image/model-training consent and must check an unchecked box before continuing. The camera is not requested until they finish the training instructions and choose **I’m ready — start training**. Declining exits without starting the camera.
- **Training Booth** uses ml5 FaceMesh to extract facial landmarks and eight face-width-normalized distance features during the final two seconds of each training countdown. One separate still photo is captured at the end for the training strip; saved photo pixels are not classifier inputs. The camera preview, saved photos, and exported strip images use a centered 4:3 crop.
- Each participant can contribute labeled feature vectors for one to four selected emotions. Every valid sample is appended to the shared browser-local dataset; the classifier is retrained from all accumulated samples after each capture. Participants can enter the Meme Booth without training if the shared dataset already contains samples. It is a simple nearest-centroid classifier, not a pretrained emotion detector, and retained examples do not guarantee accurate recognition across different people.
- Starting another participant clears the previous participant’s photos and results but keeps all landmark-feature measurements in this browser’s local storage. Samples persist across participants and page refreshes until the site’s data is cleared in browser settings. Unequal sample counts are supported, and categories with no samples are excluded from classification.
- **Meme Booth** continuously classifies live facial-expression measurements and stabilizes predictions over a short rolling window. It shows “Uncertain” when the closest category is not sufficiently confident; otherwise, a matching local cat meme is displayed. Participants choose when to capture each of four photo/meme pairs; a three-second countdown appears before each capture. Predictions interpret visible expressions and may not reflect how a participant actually feels.
- Served meme assets in `public/memeimages` are named for their matching expression category; the picker offers angry, disgusted, excited, happy, sad, scared, serious, shocked, stressed, and tired. Excited memes use `memeimages/excited.jpg` and `memeimages/excited 2.jpeg`.
- Training and Meme Booth photos use a three-second countdown. Participants can download the training strip when training finishes, then view both booth strips and download each separately as a PNG on the results screen.
- Camera frames and captured photos are held in page memory and cleared when starting another participant or closing the page. Only labeled landmark-feature vectors (not photos) are kept in local storage, scoped to this browser profile; refreshing or closing the page does not clear them. The app does not automatically expire or clear training measurements. Downloaded strips are files on the participant’s device and are not deleted by the app.
- This repository contains no application server or upload endpoint for participant data. The app does not send participant images or landmark measurements to an application server. Local storage can be accessed by this site and people with access to the browser profile, and can be cleared sooner in browser site-data settings. It loads ml5/MediaPipe dependencies; hosting and dependency-provider access/log retention is not established by this repository and should be confirmed before public participant use.
- The labels describe the expression being performed for the camera, not the participant’s actual feelings.

## Replace the meme images

The placeholder artwork lives in [`public/memes/`](./public/memes/). Each category has two clearly named SVGs:

- `sad-blue.svg`, `sad-rain.svg`
- `happy-sun.svg`, `happy-party.svg`
- `excited-wow.svg`, `excited-stars.svg`
- `scared-spooky.svg`, `scared-gasp.svg`

Replace any file with a JPG, PNG, WebP, or SVG while keeping the same filename, or update the paths in the `MEMES` object near the top of [`src/main.jsx`](./src/main.jsx). Keep the images landscape-oriented for the best fit in the strip. The app rotates between the two available local options as each meme-booth photo is captured.
