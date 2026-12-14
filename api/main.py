from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import BatchRequest, Customer, Explanation, Prediction
from src.predict import Predictor


def create_app(predictor_factory=Predictor):
    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.predictor = predictor_factory()
        except FileNotFoundError:
            app.state.predictor = None
        yield

    app = FastAPI(title="RetainIQ ML", version="1.0.0", lifespan=lifespan)

    def predictor(request):
        service = request.app.state.predictor
        if service is None:
            raise HTTPException(503, "Model unavailable. Train locally with python -m src.train and restart.")
        return service

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_ready": request.app.state.predictor is not None}

    @app.get("/model-info")
    def model_info(request: Request):
        return predictor(request).metadata

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer, request: Request):
        return predictor(request).predict([customer])[0]

    @app.post("/predict-batch", response_model=list[Prediction])
    def predict_batch(batch: BatchRequest, request: Request):
        return predictor(request).predict(batch.customers)

    @app.post("/explain", response_model=Explanation)
    def explain(customer: Customer, request: Request):
        return predictor(request).explain(customer)

    @app.get("/metrics")
    def metrics(request: Request):
        return predictor(request).report

    @app.get("/monitoring")
    def monitoring(request: Request):
        return predictor(request).monitor.summary()

    return app


app = create_app()
