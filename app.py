import json
import os
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from model import MNISTManager
from math_model import MathFormulaManager, MATH_CLASSES, format_expression, safe_eval_math

app = Flask(__name__)
manager = MNISTManager()
math_manager = MathFormulaManager()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    return jsonify({
        "device": str(manager.device).upper(),
        "is_trained": manager.is_trained,
        "history": manager.history,
    })


@app.route("/api/dataset/random")
def api_dataset_random():
    count = request.args.get("count", default=12, type=int)
    samples = manager.get_random_samples(count=count)
    return jsonify({
        "train_size": 60000,
        "test_size": 10000,
        "image_shape": "28x28",
        "num_classes": 10,
        "samples": samples,
    })


@app.route("/api/dataset/distribution")
def api_dataset_distribution():
    return jsonify({
        "mean": 0.1307,
        "std": 0.3081,
        "distribution": manager.get_class_distribution(),
    })


@app.route("/api/train/stream")
def api_train_stream():
    epochs = request.args.get("epochs", default=5, type=int)
    lr = request.args.get("lr", default=0.001, type=float)
    batch_size = request.args.get("batch_size", default=64, type=int)

    def generate():
        try:
            for event in manager.train_stream(
                epochs=epochs, lr=lr, batch_size=batch_size
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/compare-mlp")
def api_compare_mlp():
    force = request.args.get("force", default="0") == "1"
    try:
        return jsonify(manager.compare_with_mlp(force=force))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/overfit-demo")
def api_overfit_demo():
    force = request.args.get("force", default="0") == "1"
    try:
        return jsonify(manager.get_overfit_demo(force=force))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/evaluate")
def api_evaluate():
    try:
        return jsonify(manager.evaluate_model())
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "Görüntü verisi gönderilmedi."}), 400
    try:
        result = manager.preprocess_and_predict(image_data)
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Tahmin sırasında hata oluştu: {exc}"}), 500


@app.route("/api/features")
def api_features():
    source = request.args.get("source", default="last")
    try:
        return jsonify(manager.extract_feature_maps(source=source))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/math/status")
def api_math_status():
    return jsonify({
        "is_trained": math_manager.is_trained,
        "classes": MATH_CLASSES,
        "history": math_manager.history,
        "samples": math_manager.get_symbol_samples(),
    })


@app.route("/api/math/train/stream")
def api_math_train_stream():
    epochs = request.args.get("epochs", default=6, type=int)

    def generate():
        try:
            for event in math_manager.train_stream(epochs=epochs):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/math/solve", methods=["POST"])
def api_math_solve():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "Görüntü verisi gönderilmedi."}), 400
    try:
        return jsonify(math_manager.solve_formula_image(image_data))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Formül çözülemedi: {exc}"}), 500


@app.route("/api/math/eval", methods=["POST"])
def api_math_eval():
    payload = request.get_json(silent=True) or {}
    tokens = payload.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        return jsonify({"expression": "-", "result": None, "error_msg": "İfade boş."})
    clean_tokens = [str(t) for t in tokens if str(t) in MATH_CLASSES]
    expression = format_expression(clean_tokens)
    result, error_msg = safe_eval_math("".join(clean_tokens))
    return jsonify({
        "expression": expression,
        "result": result,
        "error_msg": error_msg,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"MNIST CNN Sunum Uygulaması başlatılıyor -> http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
