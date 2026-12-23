# Computerized-Adaptive-Testing-Demo
Demo Streamlit app for Computerized Adaptive Testing (CAT) using Item Response Theory (IRT) to measure the personality trait of learning agility. This application allows users to select a prior distribution, respond to a series of adaptive items, and visualize both item characteristic/information curves and the evolving posterior distribution of the latent trait (θ). ⚠️ Caveat: The app isn't intended as a valid and reliable measure of learning agility - it's purely for illustration purposes!

## Interactive demo

[Open the adaptive test](https://lstehlik2809.github.io/Computerized-Adaptive-Testing-Demo/) or download this repository and open [docs/index.html](docs/index.html) in a browser. The static version runs offline and keeps responses in memory. Reloading clears them.

Choose a uniform or standard normal prior and answer the 24 illustrative questions. The test selects the unused item with the highest Fisher information at the current posterior mean. It updates weights on 801 points from −4 to 4, with a 95% equal-tailed credible interval. The density plot divides each grid weight by the step size of 0.01. The item bank uses the original 3PL parameters, with guessing fixed at zero.

Use **Find probability** to shade a tail or an interval and sum the corresponding posterior weights. Choose fixed trait levels or distances in posterior standard deviations from the current mean. The selection updates after each answer. In the item bank, selecting an item brings its row into view even after sorting.

[Read the accompanying post](https://blog-about-people-analytics.netlify.app/posts/2025-06-02-cat-and-irt-demo/).

## Original Streamlit version

[Open the Streamlit app](https://cat-irt-demo.streamlit.app/) or install the dependencies in `requirements.txt` and run `streamlit run cat_irt_demo_streamlit.py`.
