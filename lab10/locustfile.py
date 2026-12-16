import numpy as np
from locust import HttpUser, task


SAMPLE_IMAGE = np.random.RandomState(42).uniform(0, 255, size=(28, 28)).round(1).tolist()


class FashionUser(HttpUser):
    @task
    def predict(self):
        self.client.post("/predict", json={"image": SAMPLE_IMAGE})