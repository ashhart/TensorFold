// swift-tools-version: 5.10
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import PackageDescription

let package = Package(
    name: "TensorFoldEco",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "TensorFoldEco",
            targets: ["TensorFoldEco"]
        ),
        .executable(
            name: "tf-eco-governor",
            targets: ["TensorFoldEcoCLI"]
        ),
    ],
    targets: [
        .target(
            name: "CTensorFoldPosix",
            path: "Sources/CTensorFoldPosix",
            publicHeadersPath: "include"
        ),
        .target(
            name: "TensorFoldEco",
            dependencies: ["CTensorFoldPosix"],
            path: "Sources/TensorFoldEco",
            linkerSettings: [
                .linkedFramework("IOKit"),
            ]
        ),
        .executableTarget(
            name: "TensorFoldEcoCLI",
            dependencies: ["TensorFoldEco"],
            path: "Sources/TensorFoldEcoCLI"
        ),
        .testTarget(
            name: "TensorFoldEcoTests",
            dependencies: ["TensorFoldEco"],
            path: "Tests/TensorFoldEcoTests"
        ),
    ]
)
