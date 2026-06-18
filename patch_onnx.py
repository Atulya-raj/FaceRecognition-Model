import onnx
import numpy as np

model = onnx.load("models/facenet.onnx")

# Find weight shapes
tensor_shapes = {}
for init in model.graph.initializer:
    tensor_shapes[init.name] = list(init.dims)

for node in model.graph.node:
    if node.op_type == "Conv":
        # Check if kernel_shape is missing
        has_kernel_shape = any(attr.name == "kernel_shape" for attr in node.attribute)
        if not has_kernel_shape:
            weight_name = node.input[1]
            if weight_name in tensor_shapes:
                shape = tensor_shapes[weight_name]
                # shape is [out_channels, in_channels/groups, kernel_h, kernel_w]
                if len(shape) >= 4:
                    kernel_shape = shape[2:]
                    # Create the attribute
                    attr = onnx.helper.make_attribute("kernel_shape", kernel_shape)
                    node.attribute.extend([attr])
                    print(f"Added kernel_shape {kernel_shape} to {node.name}")

onnx.save(model, "models/facenet_patched.onnx")
print("Done patching.")
