from pygrabber.dshow_graph import FilterGraph

devices = FilterGraph().get_input_devices()
for index, name in enumerate(devices):
    print(f"{index}: {name}")
