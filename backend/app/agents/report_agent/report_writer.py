def _get_active_prediction(state):
    model = state.get("specialist_selected_model")

    if model == "pneumonia":
        return state.get("pneumonia_prediction")
    if model == "covid":
        return state.get("covid_prediction")
    if model == "stroke":
        return state.get("stroke_prediction")
    if model == "tumor":
        return state.get("tumor_prediction")

    return None


def _brief_description(region, modality, label):
    return (
        f"This {modality} examination of the {region} is consistent with {label}. "
        "Clinical correlation and physician review are recommended."
    )
