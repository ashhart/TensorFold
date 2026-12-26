// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Tensorfold",
    platforms: [.macOS(.v14)],
    products: [.library(name: "Tensorfold", targets: ["Tensorfold"])],
    targets: [
        .systemLibrary(name: "CTensorfold"),
        .target(
            name: "Tensorfold",
            dependencies: ["CTensorfold"],
            linkerSettings: [
                .linkedLibrary("mlxtf", .when(platforms: [.macOS])),
                .linkedLibrary("vulkantf", .when(platforms: [.linux, .windows])),
            ]
        ),
    ]
)
