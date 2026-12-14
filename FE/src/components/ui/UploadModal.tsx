import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from "react";
import { API_BASE_URL, uploadSample, type UserSample } from "../../api";

interface UploadModalProps {
  isOpen: boolean;
  onClose: () => void;
  onUploaded: (sample: UserSample) => void;
}

const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024;
const coordinateFormatter = new Intl.NumberFormat("pl-PL", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

export function UploadModal({ isOpen, onClose, onUploaded }: UploadModalProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [caption, setCaption] = useState("");
  const [category, setCategory] = useState("");
  const [uploadedSample, setUploadedSample] = useState<UserSample | null>(null);
  const [isPreviewExpanded, setIsPreviewExpanded] = useState(false);
  const [fileError, setFileError] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [uploadSuccess, setUploadSuccess] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const previewUrlRef = useRef<string | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    };
  }, []);

  const updateSelectedFile = (file: File | null) => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = file ? URL.createObjectURL(file) : null;
    setPreviewUrl(previewUrlRef.current);
    setSelectedFile(file);
  };

  if (!isOpen) return null;

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      updateSelectedFile(null);
      setFileError("Wybierz plik graficzny.");
      event.currentTarget.value = "";
      return;
    }

    if (file.size > MAX_IMAGE_SIZE_BYTES) {
      updateSelectedFile(null);
      setFileError("Plik może mieć maksymalnie 10 MB.");
      event.currentTarget.value = "";
      return;
    }

    updateSelectedFile(file);
    setUploadedSample(null);
    setIsPreviewExpanded(false);
    setFileError("");
    setUploadError("");
    setUploadSuccess("");
  };

  const handleClearFile = () => {
    updateSelectedFile(null);
    setUploadedSample(null);
    setIsPreviewExpanded(false);
    setFileError("");
    setUploadError("");
    setUploadSuccess("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!selectedFile || isUploading) return;

    setIsUploading(true);
    setUploadError("");
    setUploadSuccess("");

    try {
      const sample = await uploadSample(
        selectedFile,
        caption.trim(),
        category.trim(),
      );
      onUploaded(sample);
      setUploadedSample(sample);
      updateSelectedFile(null);
      setCaption("");
      setCategory("");
      setIsPreviewExpanded(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setUploadSuccess("Zdjęcie dodano do wizualizacji.");
    } catch (error) {
      setUploadError(
        error instanceof Error ? error.message : "Nie udało się dodać zdjęcia.",
      );
    } finally {
      setIsUploading(false);
    }
  };

  const handleClose = () => {
    updateSelectedFile(null);
    setUploadedSample(null);
    setIsPreviewExpanded(false);
    setCaption("");
    setCategory("");
    setFileError("");
    setUploadError("");
    setUploadSuccess("");
    onClose();
  };

  return (
    <div className="modal-backdrop" onClick={handleClose}>
      <section
        className="modal-panel upload-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="upload-title"
        onClick={(event) => event.stopPropagation()}
      >
        <p className="modal-eyebrow">Import danych</p>
        <h2 className="modal-title" id="upload-title">
          Dodaj zdjęcie z gry
        </h2>
        <p className="modal-description">
          Wybierz obraz, który chcesz dodać do wizualizacji. Maksymalny rozmiar
          pliku to 10 MB.
        </p>

        <form
          className="upload-form"
          onSubmit={handleSubmit}
          aria-busy={isUploading}
        >
          <div className="upload-field">
            <span className="upload-field-label" id="upload-image-label">
              Zdjęcie
            </span>
            <input
              ref={fileInputRef}
              className="upload-file-input"
              id="upload-image"
              type="file"
              accept="image/*"
              disabled={isUploading}
              aria-labelledby="upload-image-label"
              aria-describedby={fileError ? "upload-file-error" : "upload-file-help"}
              onChange={handleFileChange}
            />
            <label className="upload-file-picker" htmlFor="upload-image">
              <span className="upload-placeholder-icon" aria-hidden="true">
                +
              </span>
              <span className="upload-placeholder-title">
                {selectedFile ? selectedFile.name : "Wybierz zdjęcie"}
              </span>
              <span className="upload-placeholder-description">
                {selectedFile
                  ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
                  : "Kliknij, aby wybrać plik graficzny"}
              </span>
            </label>
            {previewUrl && (
              <button
                className={`upload-image-preview${isPreviewExpanded ? " upload-image-preview-expanded" : ""}`}
                type="button"
                aria-label={
                  isPreviewExpanded
                    ? "Zmniejsz podgląd wybranego zdjęcia"
                    : "Powiększ podgląd wybranego zdjęcia"
                }
                aria-expanded={isPreviewExpanded}
                onClick={() => setIsPreviewExpanded((expanded) => !expanded)}
              >
                <img src={previewUrl} alt="Podgląd wybranego zdjęcia" />
                <span>{isPreviewExpanded ? "Zmniejsz" : "Kliknij, aby powiększyć"}</span>
              </button>
            )}
            {uploadedSample && (
              <div className="upload-result" role="status">
                <button
                  className={`upload-image-preview${isPreviewExpanded ? " upload-image-preview-expanded" : ""}`}
                  type="button"
                  aria-label={
                    isPreviewExpanded
                      ? "Zmniejsz podgląd dodanego zdjęcia"
                      : "Powiększ podgląd dodanego zdjęcia"
                  }
                  aria-expanded={isPreviewExpanded}
                  onClick={() => setIsPreviewExpanded((expanded) => !expanded)}
                >
                  <img
                    src={`${API_BASE_URL}${uploadedSample.image_url}`}
                    alt={uploadedSample.caption || "Dodane zdjęcie"}
                  />
                  <span>{isPreviewExpanded ? "Zmniejsz" : "Kliknij, aby powiększyć"}</span>
                </button>
                <p className="upload-result-coordinates">
                  Położenie na mapie (UMAP):{" "}
                  <span>
                    X {coordinateFormatter.format(uploadedSample.x)} · Y{" "}
                    {coordinateFormatter.format(uploadedSample.y)} · Z{" "}
                    {coordinateFormatter.format(uploadedSample.z)}
                  </span>
                </p>
                <p className="upload-field-help">
                  Widok sceny został ustawiony na dodane zdjęcie.
                </p>
              </div>
            )}
            {selectedFile && (
              <button
                className="upload-clear-button"
                type="button"
                disabled={isUploading}
                onClick={handleClearFile}
              >
                Usuń wybrane zdjęcie
              </button>
            )}
            {fileError ? (
              <p className="upload-error" id="upload-file-error" role="alert">
                {fileError}
              </p>
            ) : (
              <p className="upload-field-help" id="upload-file-help">
                Dozwolone pliki graficzne, maksymalnie 10 MB.
              </p>
            )}
          </div>

          <label className="upload-field">
            <span className="upload-field-label">Kategoria (opcjonalna)</span>
            <input
              className="upload-text-input"
              type="text"
              value={category}
              maxLength={100}
              placeholder="np. RPG"
              disabled={isUploading}
              onChange={(event) => {
                setCategory(event.currentTarget.value);
                setUploadError("");
                setUploadSuccess("");
              }}
            />
          </label>

          <label className="upload-field">
            <span className="upload-field-label">Opis (opcjonalny)</span>
            <textarea
              className="upload-text-input upload-caption-input"
              value={caption}
              maxLength={500}
              placeholder="Krótki opis zrzutu ekranu"
              disabled={isUploading}
              onChange={(event) => {
                setCaption(event.currentTarget.value);
                setUploadError("");
                setUploadSuccess("");
              }}
            />
          </label>

          {uploadError && (
            <p className="upload-error" role="alert">
              {uploadError}
            </p>
          )}
          {uploadSuccess && (
            <p className="upload-success" role="status">
              {uploadSuccess}
            </p>
          )}

          <div className="modal-footer upload-actions">
            <button
              className="modal-secondary-button"
              type="button"
              onClick={handleClose}
            >
              Zamknij
            </button>
            <button
              className="modal-close-button"
              type="submit"
              disabled={!selectedFile || isUploading}
            >
              {isUploading ? "Dodawanie..." : "Dodaj"}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
