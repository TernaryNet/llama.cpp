import Foundation
import os

struct Model: Identifiable {
    var id = UUID()
    var name: String
    var url: String
    var filename: String
    var status: String?
}

@MainActor
class LlamaState: ObservableObject {
    @Published var messageLog = ""
    @Published var cacheCleared = false
    @Published var downloadedModels: [Model] = []
    @Published var undownloadedModels: [Model] = []
    let NS_PER_S = 1_000_000_000.0

    private var llamaContext: LlamaContext?
    private var defaultModelUrl: URL? {
        Bundle.main.url(forResource: "ggml-model", withExtension: "gguf", subdirectory: "models")
        // Bundle.main.url(forResource: "llama-2-7b-chat", withExtension: "Q2_K.gguf", subdirectory: "models")
    }

    init() {
        loadModelsFromDisk()
        loadDefaultModels()

        // launched with "-q4model <file in Documents>": load it, run the bench and leave the log in Documents/q4bench.txt
        // (a run without a tap, e.g. `xcrun devicectl device process launch ... -q4model <file>`)
        if let name = UserDefaults.standard.string(forKey: "q4model") {
            Task {
                await self.autoBench(filename: name)
            }
        }
    }

    private func writeAutoLog() {
        let url = getDocumentsDirectory().appendingPathComponent("q4bench.txt")
        try? messageLog.write(to: url, atomically: true, encoding: .utf8)
    }

    // how much the app may map: the largest single reservation, and each model file in turn (all held together)
    private func addressSpaceReport() -> String {
        let gib = 1024 * 1024 * 1024
        var best = 0
        for g in 1...64 {
            let p = mmap(nil, g * gib, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)
            if p == MAP_FAILED { break }
            munmap(p, g * gib)
            best = g
        }
        var out = "auto: largest single reservation \(best) GiB\n"
        // everything the app may reserve, in 256 MiB pieces
        var pieces: [UnsafeMutableRawPointer] = []
        while pieces.count < 1024, let p = Optional(mmap(nil, gib / 4, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)), p != MAP_FAILED {
            pieces.append(p!)
        }
        for p in pieces { munmap(p, gib / 4) }
        out += String(format: "auto: total reservable %.2f GiB, memory the app may still use %.2f GiB\n", Double(pieces.count) / 4.0, Double(os_proc_available_memory()) / Double(gib))
        var held: [(UnsafeMutableRawPointer, Int)] = []
        let urls = (try? FileManager.default.contentsOfDirectory(at: getDocumentsDirectory(), includingPropertiesForKeys: nil)) ?? []
        for url in urls.sorted(by: { $0.lastPathComponent > $1.lastPathComponent }) where url.lastPathComponent.contains(".gguf") {
            let fd = open(url.path, O_RDONLY)
            if fd < 0 { continue }
            let size = Int(lseek(fd, 0, SEEK_END))
            let p = mmap(nil, size, PROT_READ, MAP_SHARED, fd, 0)
            close(fd)
            let ok = p != MAP_FAILED
            out += String(format: "auto: map %@ (%.2f GiB): %@\n", url.lastPathComponent, Double(size) / Double(gib), ok ? "ok" : "FAILED errno \(errno)")
            if ok { held.append((p!, size)) }
        }
        for (p, n) in held { munmap(p, n) }
        return out
    }

    func autoBench(filename: String) async {
        let mem = Double(ProcessInfo.processInfo.physicalMemory) / 1024.0 / 1024.0 / 1024.0
        messageLog += String(format: "auto: %@, device memory %.1f GiB\n", filename, mem)
        messageLog += addressSpaceReport()
        writeAutoLog()
        do {
            try loadModel(modelUrl: getDocumentsDirectory().appendingPathComponent(filename))
        } catch {
            messageLog += "auto: load failed\n"
            writeAutoLog()
            return
        }
        writeAutoLog()
        await bench()
        // -q4prompt Some_words: a short completion after the bench, to see that the text is sound ("_" stands for a space)
        if let prompt = UserDefaults.standard.string(forKey: "q4prompt"), let llamaContext {
            let text = prompt.replacingOccurrences(of: "_", with: " ")
            await llamaContext.set_n_len(96)
            await llamaContext.completion_init(text: text)
            messageLog += "auto: completion: \(text)"
            let t0 = DispatchTime.now().uptimeNanoseconds
            var n = 0
            while await !llamaContext.is_done {
                messageLog += await llamaContext.completion_loop()
                n += 1
            }
            messageLog += String(format: "\nauto: %d tokens, %.1f t/s\n", n, Double(n) / (Double(DispatchTime.now().uptimeNanoseconds - t0) / NS_PER_S))
            await llamaContext.clear()
        }
        messageLog += "auto: done\n"
        writeAutoLog()
    }

    private func loadModelsFromDisk() {
        do {
            let documentsURL = getDocumentsDirectory()
            let modelURLs = try FileManager.default.contentsOfDirectory(at: documentsURL, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsSubdirectoryDescendants])
            for modelURL in modelURLs {
                // the n-gram table of a Qwen4 file and the second (empty) part load with their model
                if modelURL.lastPathComponent.hasSuffix(".gguf_file") || modelURL.lastPathComponent.hasSuffix("-00002-of-00002.gguf") {
                    continue
                }
                let modelName = modelURL.deletingPathExtension().lastPathComponent
                downloadedModels.append(Model(name: modelName, url: "", filename: modelURL.lastPathComponent, status: "downloaded"))
            }
        } catch {
            print("Error loading models from disk: \(error)")
        }
    }

    private func loadDefaultModels() {
        do {
            try loadModel(modelUrl: defaultModelUrl)
        } catch {
            messageLog += "Error!\n"
        }

        for model in defaultModels {
            let fileURL = getDocumentsDirectory().appendingPathComponent(model.filename)
            if FileManager.default.fileExists(atPath: fileURL.path) {

            } else {
                var undownloadedModel = model
                undownloadedModel.status = "download"
                undownloadedModels.append(undownloadedModel)
            }
        }
    }

    func getDocumentsDirectory() -> URL {
        let paths = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)
        return paths[0]
    }
    private let defaultModels: [Model] = [
        Model(name: "TinyLlama-1.1B (Q4_0, 0.6 GiB)",url: "https://huggingface.co/TheBloke/TinyLlama-1.1B-1T-OpenOrca-GGUF/resolve/main/tinyllama-1.1b-1t-openorca.Q4_0.gguf?download=true",filename: "tinyllama-1.1b-1t-openorca.Q4_0.gguf", status: "download"),
        Model(
            name: "TinyLlama-1.1B Chat (Q8_0, 1.1 GiB)",
            url: "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q8_0.gguf?download=true",
            filename: "tinyllama-1.1b-chat-v1.0.Q8_0.gguf", status: "download"
        ),

        Model(
            name: "TinyLlama-1.1B (F16, 2.2 GiB)",
            url: "https://huggingface.co/ggml-org/models/resolve/main/tinyllama-1.1b/ggml-model-f16.gguf?download=true",
            filename: "tinyllama-1.1b-f16.gguf", status: "download"
        ),

        Model(
            name: "Phi-2.7B (Q4_0, 1.6 GiB)",
            url: "https://huggingface.co/ggml-org/models/resolve/main/phi-2/ggml-model-q4_0.gguf?download=true",
            filename: "phi-2-q4_0.gguf", status: "download"
        ),

        Model(
            name: "Phi-2.7B (Q8_0, 2.8 GiB)",
            url: "https://huggingface.co/ggml-org/models/resolve/main/phi-2/ggml-model-q8_0.gguf?download=true",
            filename: "phi-2-q8_0.gguf", status: "download"
        ),

        Model(
            name: "Mistral-7B-v0.1 (Q4_0, 3.8 GiB)",
            url: "https://huggingface.co/TheBloke/Mistral-7B-v0.1-GGUF/resolve/main/mistral-7b-v0.1.Q4_0.gguf?download=true",
            filename: "mistral-7b-v0.1.Q4_0.gguf", status: "download"
        ),
        Model(
            name: "OpenHermes-2.5-Mistral-7B (Q3_K_M, 3.52 GiB)",
            url: "https://huggingface.co/TheBloke/OpenHermes-2.5-Mistral-7B-GGUF/resolve/main/openhermes-2.5-mistral-7b.Q3_K_M.gguf?download=true",
            filename: "openhermes-2.5-mistral-7b.Q3_K_M.gguf", status: "download"
        )
    ]
    func loadModel(modelUrl: URL?) throws {
        if let modelUrl {
            messageLog += "Loading model...\n"
            llamaContext = try LlamaContext.create_context(path: modelUrl.path())
            messageLog += "Loaded model \(modelUrl.lastPathComponent)\n"

            // Assuming that the model is successfully loaded, update the downloaded models
            updateDownloadedModels(modelName: modelUrl.lastPathComponent, status: "downloaded")
        } else {
            messageLog += "Load a model from the list below\n"
        }
    }


    private func updateDownloadedModels(modelName: String, status: String) {
        undownloadedModels.removeAll { $0.name == modelName }
    }


    func complete(text: String) async {
        guard let llamaContext else {
            return
        }

        let t_start = DispatchTime.now().uptimeNanoseconds
        await llamaContext.completion_init(text: text)
        let t_heat_end = DispatchTime.now().uptimeNanoseconds
        let t_heat = Double(t_heat_end - t_start) / NS_PER_S

        messageLog += "\(text)"

        Task.detached {
            while await !llamaContext.is_done {
                let result = await llamaContext.completion_loop()
                await MainActor.run {
                    self.messageLog += "\(result)"
                }
            }

            let t_end = DispatchTime.now().uptimeNanoseconds
            let t_generation = Double(t_end - t_heat_end) / self.NS_PER_S
            let tokens_per_second = Double(await llamaContext.n_len) / t_generation

            await llamaContext.clear()

            await MainActor.run {
                self.messageLog += """
                    \n
                    Done
                    Heat up took \(t_heat)s
                    Generated \(tokens_per_second) t/s\n
                    """
            }
        }
    }

    func bench() async {
        guard let llamaContext else {
            return
        }

        messageLog += "\n"
        messageLog += "Running benchmark...\n"
        messageLog += "Model info: "
        messageLog += await llamaContext.model_info() + "\n"

        let t_start = DispatchTime.now().uptimeNanoseconds
        let _ = await llamaContext.bench(pp: 8, tg: 4, pl: 1) // heat up
        let t_end = DispatchTime.now().uptimeNanoseconds

        let t_heat = Double(t_end - t_start) / NS_PER_S
        messageLog += "Heat up time: \(t_heat) seconds, please wait...\n"

        // the first run also compiles the Metal kernels of the model's weight types: more than a minute is a slow device
        if t_heat > 60.0 {
            messageLog += "Heat up time is too long, aborting benchmark\n"
            return
        }

        let result = await llamaContext.bench(pp: 512, tg: 128, pl: 1, nr: 3)

        messageLog += "\(result)"
        messageLog += "\n"
    }

    func clear() async {
        guard let llamaContext else {
            return
        }

        await llamaContext.clear()
        messageLog = ""
    }
}
