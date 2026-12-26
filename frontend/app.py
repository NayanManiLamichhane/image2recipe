
import os
import requests
import streamlit as st
from PIL import Image
from io import BytesIO


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Snap2Recipe AI",
    page_icon="🍳",
    layout="centered"
)


# BACKEND CONFIGURATION

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)


# USER INTERFACE

st.title("🍳 Snap2Recipe AI")

st.write(
    "Turn a food photo into a delicious recipe."
)

st.divider()


# IMAGE UPLOAD

uploaded_image = st.file_uploader(
    "Upload a photo of your food",
    type=["jpg", "jpeg", "png"]
)


if uploaded_image:

    image_bytes = uploaded_image.getvalue()

    try:
        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        st.image(
            image,
            caption="Your uploaded food image",
            width="stretch"
        )

    except Exception:
        st.error("Invalid image file.")
        st.stop()


    # GENERATE RECIPE BUTTON

    if st.button(
        "✨ Generate My Recipe",
        type="primary",
        width="stretch"
    ):

        try:

            with st.spinner(
                "Identifying food and generating your recipe..."
            ):

                response = requests.post(
                    f"{API_URL.rstrip('/')}/generate",
                    files={
                        "file": (
                            uploaded_image.name,
                            image_bytes,
                            uploaded_image.type
                        )
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()


            # DISPLAY TOP 3 PREDICTIONS

            st.divider()

            st.subheader("Top 3 Predictions")

            predictions = result["predictions"]

            for item in predictions:

                food_name = (
                    item["food"]
                    .replace("_", " ")
                    .title()
                )

                confidence = item["confidence"]

                st.write(
                    f"**{food_name}** - {confidence:.2%}"
                )

                st.progress(
                    min(max(confidence, 0.0), 1.0)
                )


            # DISPLAY GENERATED RECIPE

            predicted_food = result["predicted_food"]

            food_title = (
                predicted_food
                .replace("_", " ")
                .title()
            )

            st.divider()

            st.subheader(
                f"Recipe for {food_title}"
            )

            recipe = result["recipe"]

            st.markdown(recipe)


            # DOWNLOAD RECIPE

            st.download_button(
                label="📥 Download Recipe",
                data=recipe,
                file_name=f"{predicted_food}_recipe.txt",
                mime="text/plain",
                width="stretch"
            )


        except requests.exceptions.Timeout:

            st.error(
                "The request timed out. "
                "Please try again."
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the backend. "
                "Please check whether the API is running."
            )

        except requests.exceptions.HTTPError as error:

            try:
                detail = response.json().get(
                    "detail",
                    str(error)
                )
            except Exception:
                detail = str(error)

            st.error(f"Backend error: {detail}")

        except Exception as error:

            st.error(f"Something went wrong: {error}")
