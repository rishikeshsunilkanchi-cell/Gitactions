import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


with open("iris_model.json", "r", encoding="utf-8") as model_file:
    CENTROID_MODEL = json.load(model_file)["centroids"]


def squared_distance(left, right):
    return sum((left[index] - right[index]) ** 2 for index in range(4))


class PredictionHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "healthy"})
            return

        if self.path == "/":
            self.send_json(200, {
                "message": "Iris ML prediction service",
                "endpoints": {
                    "health": "GET /health",
                    "predict": "POST /predict",
                },
            })
            return

        self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/predict":
            self.send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, ValueError):
            self.send_json(400, {"error": "Request body must contain valid JSON"})
            return

        features = data.get("features") if isinstance(data, dict) else None
        if not isinstance(features, list) or len(features) != 4:
            self.send_json(400, {"error": "'features' must be an array containing 4 numbers"})
            return

        if not all(isinstance(value, (int, float)) for value in features):
            self.send_json(400, {"error": "Every feature must be a number"})
            return

        class_name = min(
            CENTROID_MODEL,
            key=lambda name: squared_distance(features, CENTROID_MODEL[name]),
        )
        self.send_json(200, {
            "prediction": class_name,
            "class_name": class_name,
        })

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 5000), PredictionHandler)
    print("Iris prediction API listening on port 5000")
    server.serve_forever()
