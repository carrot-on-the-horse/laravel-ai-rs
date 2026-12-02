//! Ported from tests/Feature/Providers/OpenAi/ImageEditTest.php.

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::UploadedFile;
use laravel::http::client::{self, FakeResponse, Request};
use laravel::prelude::*;
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{Document, File, Image as ImageFile};
use laravel_ai_rs::image::{Image, ImageResponse, PendingImageGeneration};
use laravel_ai_rs::Error;
use serde_json::json;

use crate::common::openai;

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeOpenAiImageEditResponse()`.
fn edit_response() -> FakeResponse {
    client::response().json(json!({"data": [{"b64_json": base64("edited-image")}]}))
}

fn source() -> File {
    ImageFile::from_base64(base64("source-bytes"), Some("image/png"))
}

/// PHP's `$request->hasFile($name, $contents, $filename)`.
fn has_file(request: &Request, name: &str, contents: &str, file_name: Option<&str>) -> bool {
    request
        .files()
        .iter()
        .any(|file| file.name() == name && file.contents() == contents.as_bytes() && file_name.is_none_or(|n| file.file_name() == n))
}

async fn generate(pending: PendingImageGeneration, model: &str) -> Result<ImageResponse, Error> {
    pending.provider("openai").model(model).generate().await
}

fn images_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
            config.section_mut::<Filesystems>().add_disk("images", LocalDisk::new(std::env::temp_dir().join("ai-images")));
        })
        .create()
}

#[laravel::test(app = openai::app)]
async fn a_base64_image_is_sent_to_the_edits_endpoint_as_the_image_content(_app: Application) {
    let http = client::fake().with("*", edit_response());

    generate(Image::of("Make it brighter").attachments([source()]), "gpt-image-1").await.unwrap();

    let sent = http.sent();
    assert!(sent[0].url().ends_with("images/edits"));
    assert!(has_file(&sent[0], "image[]", "source-bytes", Some("image.png")));
}

#[laravel::test(app = openai::app)]
async fn a_remote_image_is_fetched_and_sent_as_the_image_content(_app: Application) {
    let http = client::fake().with("example.com/*", "remote-bytes").with("*", edit_response());

    generate(Image::of("Make it brighter").attachments([ImageFile::from_url("https://example.com/source.png").with_mime_type("image/png")]), "gpt-image-1")
        .await
        .unwrap();

    assert!(http.sent().iter().any(|r| has_file(r, "image[]", "remote-bytes", None)));
}

#[laravel::test(app = openai::app)]
async fn a_local_image_is_sent_as_the_image_content(_app: Application) {
    let http = client::fake().with("*", edit_response());
    let path = std::env::temp_dir().join(format!("ai-{}.png", laravel_ai_rs::support::uuid()));
    std::fs::write(&path, "local-bytes").unwrap();

    generate(Image::of("Make it brighter").attachments([ImageFile::from_path(&path).with_mime_type("image/png")]), "gpt-image-1").await.unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(has_file(&http.sent()[0], "image[]", "local-bytes", None));
}

#[laravel::test(app = images_app)]
async fn a_stored_image_is_sent_as_the_image_content(_app: Application) {
    let http = client::fake().with("*", edit_response());
    laravel::storage::fake("images").unwrap().put("source.png", "stored-bytes").await.unwrap();

    generate(Image::of("Make it brighter").attachments([ImageFile::from_storage("source.png", Some("images"))]), "gpt-image-1").await.unwrap();

    assert!(has_file(&http.sent()[0], "image[]", "stored-bytes", None));
}

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

async fn edit_upload(Valid(form): Valid<Upload>) -> String {
    let response = Image::of("Make it brighter").attachments([File::from(form.file)]).provider("openai").model("gpt-image-1").generate().await.unwrap();
    response.len().to_string()
}

fn upload_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/edit", edit_upload);
            });
        })
        .create()
}

#[laravel::test(app = upload_app)]
async fn an_uploaded_file_is_sent_as_the_image_content(app: Application) {
    let http = client::fake().with("api.openai.com/*", edit_response());

    app.post("/api/edit").attach("file", client::Attachment::from_data("uploaded-bytes", "source.png").mime("image/png")).await.assert_ok();

    assert!(has_file(&http.sent()[0], "image[]", "uploaded-bytes", None));
}

async fn unsupported(attachment: File) {
    let _http = client::fake().with("*", edit_response());

    let error = generate(Image::of("Make it brighter").attachments([attachment]), "gpt-image-1").await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("Unsupported image attachment type")), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn a_provider_image_cannot_be_used_for_edits(_app: Application) {
    unsupported(ImageFile::from_id("file-123")).await;
}

#[laravel::test(app = openai::app)]
async fn a_document_attachment_cannot_be_used_for_edits(_app: Application) {
    unsupported(Document::from_path("/tmp/source.pdf").with_mime_type("application/pdf")).await;
}

#[laravel::test(app = openai::app)]
async fn non_gpt_image_models_send_a_single_image_field(_app: Application) {
    let http = client::fake().with("*", edit_response());

    generate(Image::of("Make it brighter").attachments([source()]), "dall-e-2").await.unwrap();

    assert!(has_file(&http.sent()[0], "image", "source-bytes", Some("image.png")));
}

#[laravel::test(app = openai::app)]
async fn chatgpt_image_models_send_the_image_as_a_gpt_image_edit(_app: Application) {
    let http = client::fake().with("*", edit_response());

    generate(Image::of("Make it brighter").attachments([source()]), "chatgpt-image-latest").await.unwrap();

    let sent = http.sent();
    assert!(has_file(&sent[0], "image[]", "source-bytes", Some("image.png")));
    assert_eq!(sent[0].data()["moderation"], "low");
    assert!(sent[0].data().get("response_format").is_none());
}

#[laravel::test(app = openai::app)]
async fn gpt_image_edits_send_moderation_low_by_default(_app: Application) {
    let http = client::fake().with("*", edit_response());

    generate(Image::of("Make it brighter").attachments([source()]), "gpt-image-1").await.unwrap();

    assert_eq!(http.sent()[0].data()["moderation"], "low");
}

#[laravel::test(app = openai::app)]
async fn gpt_image_edits_moderation_can_be_set_through_provider_options(_app: Application) {
    let http = client::fake().with("*", edit_response());

    generate(Image::of("Make it brighter").attachments([source()]).with_provider_options(json!({"moderation": "auto"})), "gpt-image-1").await.unwrap();

    assert_eq!(http.sent()[0].data()["moderation"], "auto");
}

#[laravel::test(app = images_app)]
async fn a_mask_given_as_a_provider_option_is_sent_as_the_mask_file(_app: Application) {
    let http = client::fake().with("*", edit_response());
    laravel::storage::fake("images").unwrap().put("mask.png", "mask-bytes").await.unwrap();

    let mask = ImageFile::from_storage("mask.png", Some("images")).to_value();
    generate(Image::of("Remove the selected object").attachments([source()]).with_provider_options(json!({"mask": mask})), "gpt-image-2").await.unwrap();

    let sent = http.sent();
    assert!(has_file(&sent[0], "image[]", "source-bytes", Some("image.png")));
    assert!(has_file(&sent[0], "mask", "mask-bytes", Some("mask.png")));
    assert_eq!(sent[0].files().iter().filter(|f| f.name() == "mask").count(), 1);
    assert!(sent[0].data().get("mask").is_none());
}

#[laravel::test(app = openai::app)]
async fn a_provider_image_cannot_be_used_as_a_mask(_app: Application) {
    let _http = client::fake().with("*", edit_response());

    let mask = ImageFile::from_id("file-123").to_value();
    let error = generate(Image::of("Remove the selected object").attachments([source()]).with_provider_options(json!({"mask": mask})), "gpt-image-2")
        .await
        .unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("Unsupported image attachment type")), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn a_mask_cannot_be_used_without_an_image_to_edit(_app: Application) {
    let _http = client::fake().with("*", edit_response());

    let mask = ImageFile::from_base64(base64("mask-bytes"), Some("image/png")).to_value();
    let error = generate(Image::of("Remove the selected object").with_provider_options(json!({"mask": mask})), "gpt-image-2").await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m == "An image mask can only be used when editing an attached image."), "{error:?}");
}
