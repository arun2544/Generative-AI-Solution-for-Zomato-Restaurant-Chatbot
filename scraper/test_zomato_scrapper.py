import pandas as pd
from selenium import webdriver
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import time


restaurant_links = [
    "https://www.zomato.com/kanpur"
]

all_urls = []
all_rest_name = []
all_ratings = []
all_price = []
all_cuisine = []
all_images = []


driver = webdriver.Chrome()

for link in restaurant_links:
    driver.get(link)
    time.sleep(2)

    scroll_pause_time = 1.8
    screen_height = driver.execute_script("return window.screen.height;")
    i = 1

    while True:
        driver.execute_script(
            f"window.scrollTo(0, {screen_height * i});"
        )
        i += 1
        time.sleep(scroll_pause_time)

        scroll_height = driver.execute_script(
            "return document.body.scrollHeight;"
        )

        if screen_height * i > scroll_height:
            break

    soup = BeautifulSoup(driver.page_source, "html.parser")
    divs = soup.find_all("div", class_="jumbo-tracker")

    restaurant_count = 0

    for parent in divs:

        if restaurant_count >= 10:
            break

        name_tag = parent.find("h4")

        if name_tag is None:
            continue

        rest_name = name_tag.get_text(strip=True)

        link_tag = parent.find("a")

        if link_tag is None:
            continue

        restaurant_url = urljoin(
            "https://www.zomato.com",
            link_tag.get("href")
        )

        try:
            rating_tag = (
                parent.div.a.next_sibling
                .div.div.div.div.div.div.div
                .get_text(strip=True)
            )
        except AttributeError:
            rating_tag = None

        try:
            price_tag = (
                parent.div.a.next_sibling
                .p.next_sibling
                .get_text(strip=True)
            )
        except AttributeError:
            price_tag = None

        try:
            cuisine_tag = (
                parent.div.a.next_sibling
                .p.get_text(strip=True)
            )
        except AttributeError:
            cuisine_tag = None

        image_tag = parent.find("img")

        if image_tag:
            image_url = image_tag.get("src")
        else:
            image_url = None

        all_urls.append(restaurant_url)
        all_rest_name.append(rest_name)
        all_ratings.append(rating_tag)
        all_price.append(price_tag)
        all_cuisine.append(cuisine_tag)
        all_images.append(image_url)

        restaurant_count += 1


df = pd.DataFrame({
    "links": all_urls,
    "names": all_rest_name,
    "ratings": all_ratings,
    "price for one": all_price,
    "cuisine": all_cuisine,
    "images": all_images
})

df.to_csv(
    "data/restaurant_data.csv",
    index=False
)

print(df)

driver.quit()