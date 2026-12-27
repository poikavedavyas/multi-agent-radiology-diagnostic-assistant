from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent


def specialist_node(state):
    try:
        agent = SpecialistAgent()
        result = agent.predict(
            state["image_tensor"],
            state["region_label"],
            state["modality_label"],
        )

        state["specialist_selected_model"] = result.selected_model
        state["pneumonia_prediction"] = result.pneumonia_prediction
        state["covid_prediction"] = result.covid_prediction
        state["stroke_prediction"] = result.stroke_prediction
        state["tumor_prediction"] = result.tumor_prediction

        return state

    except Exception as e:
        state["specialist_error"] = str(e)
        return state