#wavelength in nm to meters
def wavelength_meters(text):
    text=text.strip()
    if not text:
        return None 
    try:
        nm=float(text)
        return nm*1e-9
    except ValueError:
        return None

    
def wavelength_from_name(name_string, wavelength1, wavelength2, wavelength3):
    return {"1": wavelength1, "2": wavelength2, "3": wavelength3}.get(name_string)

def index_wavelength(ui, idx):
    names={0: "lineEdit4", 1: "lineEdit5", 2: "lineEdit6"}
    widget=getattr(ui,names.get(idx,""),None)
    return widget.text().strip() if widget else ""

def change_analysis_scale_value(value):
    return float(value)*1e-6 #um to m