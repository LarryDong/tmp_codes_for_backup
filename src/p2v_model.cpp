
#include "p2v_model.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceType.h"

#include <Eigen/src/Core/Matrix.h>
#include <memory>
#include <omp.h>

using namespace std;



P2V_Encoder_ONNX::P2V_Encoder_ONNX(const std::string& onnx_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "p2v_header"),
      session_(nullptr),
      meminfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    Ort::SessionOptions so;
    const int intra_num_cpu = 2;        // not effect too-much defaut:2
    const int inter_num_cpu = 1;
    so.SetIntraOpNumThreads(intra_num_cpu);
    so.SetInterOpNumThreads(inter_num_cpu);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, onnx_path.c_str(), so);
}


std::vector<float> P2V_Encoder_ONNX::infer(const float* pts, const uint8_t* mask, int K){

    const int64_t pts_shape[3]  = {1, K, 3};
    const int64_t mask_shape[2] = {1, K};

    // pts tensor
    Ort::Value ort_pts = Ort::Value::CreateTensor<float>(
        meminfo_,
        const_cast<float*>(pts),
        1 * K * 3,
        pts_shape,
        3
    );

    // mask → bool（⚠️ 非常关键）
    std::unique_ptr<bool[]> mask_bool(new bool[K]);
    for (int i = 0; i < K; ++i)
        mask_bool[i] = (mask[i] != 0);

    Ort::Value ort_mask = Ort::Value::CreateTensor<bool>(
        meminfo_,
        mask_bool.get(),
        K,
        mask_shape,
        2
    );

    std::array<Ort::Value, 2> inputs = {
        std::move(ort_pts),
        std::move(ort_mask)
    };

    auto outputs = session_.Run(
        Ort::RunOptions{nullptr},
        input_names_,
        inputs.data(),
        2,
        output_names_,
        1
    );

    float* out = outputs[0].GetTensorMutableData<float>();
    return std::vector<float>(out, out + 64);
}



P2V_Decoder_ONNX::P2V_Decoder_ONNX(const std::string& onnx_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "p2v_decoder"),
      session_(nullptr),
      meminfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    Ort::SessionOptions so;
    const int intra_num_cpu = 4;        // default: 2~4. >4 much slow!!!
    const int inter_num_cpu = 1;
    so.SetIntraOpNumThreads(intra_num_cpu);
    so.SetInterOpNumThreads(inter_num_cpu);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, onnx_path.c_str(), so);
}


void P2V_Decoder_ONNX::infer(const float* feat, const float* u, const uint8_t* mask, int B, int Nn, float* out) {
// std::vector<std::vector<float>> P2V_Decoder_ONNX::infer(const float* feat, const float* u, const uint8_t* mask, int B, int Nn) {

    const int64_t feat_shape[3] = {B, Nn, 64}; // feat: [B, Nn, 64]
    const int64_t u_shape[2] = {B, 3};         // u: [B, 3]
    const int64_t mask_shape[2] = {B, Nn};     // mask: [B, Nn]

    // feat tensor
    Ort::Value ort_feat = Ort::Value::CreateTensor<float>(
        meminfo_,
        const_cast<float*>(feat),
        B * Nn * 64,
        feat_shape,
        3
    );

    // u tensor
    Ort::Value ort_u = Ort::Value::CreateTensor<float>(
        meminfo_,
        const_cast<float*>(u),
        B * 3,
        u_shape,
        2
    );

    // mask tensor (bool 类型)
    std::unique_ptr<bool[]> mask_bool(new bool[B * Nn]);
    for (int i = 0; i < B * Nn; ++i)
        mask_bool[i] = (mask[i] != 0);

    Ort::Value ort_mask = Ort::Value::CreateTensor<bool>(
        meminfo_,
        mask_bool.get(),
        B * Nn,
        mask_shape,
        2
    );

    std::array<Ort::Value, 3> inputs = {// names should keep the same as `convert_to_onnx.py` output
        std::move(ort_feat),
        std::move(ort_u),
        std::move(ort_mask)
    };

    auto outputs = session_.Run(
        Ort::RunOptions{nullptr},
        input_names_,
        inputs.data(),
        3,
        output_names_,
        4
    );

    float* p2v_data = outputs[0].GetTensorMutableData<float>();  // [B, 3]
    float* sigma_data = outputs[1].GetTensorMutableData<float>();  // [B, 1]
    float* score_data = outputs[2].GetTensorMutableData<float>();  // [B, 1]
    float* phi_data = outputs[3].GetTensorMutableData<float>();  // [B, 1]

    std::vector<std::vector<float>> result(B);
    // --- pack into out[B,6] ---
    // out[i*6 + 0..2] = p2v, out[i*6+3]=sigma, +4 score, +5 phi
    for (int i = 0; i < B; ++i) {
        out[i*6 + 0] = p2v_data[i*3 + 0];
        out[i*6 + 1] = p2v_data[i*3 + 1];
        out[i*6 + 2] = p2v_data[i*3 + 2];
        out[i*6 + 3] = sigma_data[i];
        out[i*6 + 4] = score_data[i];
        out[i*6 + 5] = phi_data[i];
    }
}


/////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////// Split model //////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
P2V_Split::P2V_Split(const string& encoder, const string& decoder, torch::Device dev)
    : device_(dev){

    try{
        // string header_pt = model_dir + "p2v_header.pt";
        // string decoder_pt = model_dir + "p2v_decoder.pt";
        p2v_header_ = torch::jit::load(encoder,  device_);
        p2v_decoder_ = torch::jit::load(decoder, device_);

        cout << "<== Loaded encoder: " << encoder << " to device: " << device_ << endl;
        cout << "<== Loaded decoder: " << decoder << " to device: " << device_ << endl;

    }
    catch(const c10::Error& e){
        cerr << "Load header/decoder model failed: " << e.msg() << endl;
        std::abort();
    }
    torch::NoGradGuard no_grad;
    p2v_header_.eval();
    p2v_decoder_.eval();


    // cout << "-------------------------------------------------------" << endl;
    // cout << "--------- Model output: Header  " << endl;
    // auto method = p2v_header_.get_method("forward");
    // std::cout << method.function().getSchema() << std::endl;
    // cout << "--------- Model output: Encoder  " << endl;
    // method = p2v_decoder_.get_method("forward");
    // std::cout << method.function().getSchema() << std::endl;
    // cout << "-------------------------------------------------------" << endl;

    // calculate other parameters. frequency and embedding.
    freqs_.resize(0);
    std::vector<float> ff = {1.0f, 2.0f, 4.0f};
    float two_pi = 2.0f * static_cast<float>(M_PI); // 或者 2 * acos(-1.0f)
    for (auto &f : ff)
        freqs_.push_back(f * two_pi);

    // calculate embeddings.
    std::vector<float> vals;
    vals.reserve(Nn * C); // 27*3
    for (int dx : {-1, 0, 1}) {
        for (int dy : {-1, 0, 1}) {
            for (int dz : {-1, 0, 1}) {
                vals.push_back(static_cast<float>(dx));
                vals.push_back(static_cast<float>(dy));
                vals.push_back(static_cast<float>(dz));
            }
        }
    }
    delta_27_ = torch::from_blob(vals.data(), {27, 3}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
    // delta_27 size is kept as 1, not batch. Because memcpy used b.
    delta_27_ = delta_27_.unsqueeze(0).expand({1, -1, -1}).to(torch::kFloat32).to(device_).contiguous();    
}


// void P2VModel::predict()
void P2V_Split::fourior_encoding(const V3D& q_local){
    auto q = q_local;
    std::vector<float> base = {float(q.x()), float(q.y()), float(q.z())};
    std::vector<float> encoded;
    encoded.reserve(21);
    encoded.insert(encoded.end(), base.begin(), base.end());

    for (float f : freqs_) {
        for (int i = 0; i < 3; ++i)
            encoded.push_back(std::sin(f * base[i]));
        for (int i = 0; i < 3; ++i)
            encoded.push_back(std::cos(f * base[i]));
    }

    auto cpu_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto upe_cpu = torch::from_blob(encoded.data(), {1, (long)encoded.size()}, cpu_opts).clone();
    auto u_cpu = torch::from_blob(base.data(), {1, (long)base.size()}, cpu_opts).clone();   // save u_ only

    u_pe_ = upe_cpu.to(device_, /*non_blocking=*/false);
    u_ = u_cpu.to(device_, /*non_blocking=*/false);
}



