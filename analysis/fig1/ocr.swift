import Foundation
import Vision
import AppKit

let path = CommandLine.arguments[1]
guard let img = NSImage(contentsOfFile: path),
      let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
let W = Double(cg.width), H = Double(cg.height)
var out: [[String: Any]] = []
let req = VNRecognizeTextRequest { request, _ in
    for obs in (request.results as? [VNRecognizedTextObservation]) ?? [] {
        guard let cand = obs.topCandidates(1).first else { continue }
        let bb = obs.boundingBox
        out.append(["text": cand.string, "conf": Double(cand.confidence),
                     "x0": bb.minX * W, "y0": (1 - bb.maxY) * H, "x1": bb.maxX * W, "y1": (1 - bb.minY) * H])
    }
}
req.recognitionLevel = .accurate
req.usesLanguageCorrection = false
req.minimumTextHeight = 0.005
let handler = VNImageRequestHandler(cgImage: cg, options: [:])
try handler.perform([req])
let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
print(String(data: data, encoding: .utf8)!)
